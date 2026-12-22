"""Contract tests for SepClip Stream Intentional lambda v4 (v3 with per-head trace lambdas); run through mlq. CUDA is required: absence fails, it does not skip."""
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
from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_intentional_v2 as frozen_v2
from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_intentional_v3 as frozen_v3
from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_intentional_lambda_v4 as trial
from cleanrl.shared.runtime import configure_runtime

pytestmark = pytest.mark.cuda
D, A = 17, 6
DEVICE = "cuda"
TRIAL_PATH = Path(trial.__file__)
DECAY = 0.99 * 0.8  # Both heads at the default lambdas; split runs use 0.99 * lambda_label.
SPLIT = dict(trace_lambda_actor=0.95, trace_lambda_critic=0.8)  # The non-default pair the trials run.
LAMBDA_CASES = (None, SPLIT, dict(trace_lambda_actor=0.8, trace_lambda_critic=0.95))
LAMBDA_IDS = ("default", "actor_095", "critic_095")
K = 4.0  # The default, restated: every autograd reference below is written from the formula, not from the trainer.


def reference_concentrations(y, k=K):
    return (1.0 + k * F.softplus(y)).chunk(2, dim=-1)


@pytest.fixture(autouse=True)
def seeded():
    assert torch.cuda.is_available(), "these tests must really run on CUDA"
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(5)
    np.random.seed(5)


def spaces():
    return SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (D,)),
                           single_action_space=gym.spaces.Box(-1.0, 1.0, (A,)))


def built(dtype=torch.float64, seed=1, module=trial, **extra):
    torch.manual_seed(seed)
    agent = module.Agent(spaces()).to(DEVICE, dtype=dtype)
    agent.normalize_matrices()
    return agent, module.Args(compile=False, **extra)


def lambdas_of(extra):
    """(actor, critic) lambdas of an Args override; None means the defaults, which are never passed explicitly."""
    extra = extra or {}
    return extra.get("trace_lambda_actor", 0.8), extra.get("trace_lambda_critic", 0.8)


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


def toy_agrees(module, normalize_delta, eta=0.05, steps=620, lamda=0.8):
    """True if the module's head follows the reference at each step and in all final state."""
    script = toy_script(steps)
    shapes = [g.shape for g in script[0][0]]
    rng = np.random.default_rng(9)
    starts = [rng.normal(size=s) for s in shapes]
    params = [torch.as_tensor(s, device=DEVICE, dtype=torch.float64).clone() for s in starts]
    ref_params = list(starts)
    reference = SourceReference(shapes, eta, normalize_delta, lamda=lamda)
    head = module.IntentionalHead(params, eta, normalize_delta, decay=0.99 * lamda)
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


def learner_agrees(module, steps=30, tolerance=1e-10, lambdas=None):
    """A real network: autograd gradients, the reference optimizer and a hand retraction, against the learner."""
    agent, args = built(module=module, **(lambdas or {}))
    lambda_actor, lambda_critic = lambdas_of(lambdas)
    twin = copy.deepcopy(agent)
    learner = module.StreamLearner(agent, args)
    params = {label: [p for _, p, _ in getattr(twin, label).blocks()] for label in ("critic", "actor")}
    refs = {"critic": SourceReference([tuple(p.shape) for p in params["critic"]], 0.5, False, lamda=lambda_critic),
            "actor": SourceReference([tuple(p.shape) for p in params["actor"]], 0.05, True, lamda=lambda_actor)}
    torch.manual_seed(77)
    x = observations(1)
    learner.begin(x)
    for item in fixed_transitions(steps):
        value = twin.critic.tape(x)["y"].sum()
        with torch.no_grad():
            target = twin.critic.tape(item.x_transition)["y"].sum()
        delta = (item.reward + 0.99 * (1.0 - item.terminated) * target - value).item()
        y = twin.actor.tape(x)["y"]
        a, b = reference_concentrations(y)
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


@pytest.mark.parametrize("lamda", (0.8, 0.95))
@pytest.mark.parametrize("normalize_delta, eta", ((False, 0.5), (True, 0.05)), ids=("value", "policy"))
def test_head_follows_the_independent_reference_on_a_toy(normalize_delta, eta, lamda):
    assert toy_agrees(trial, normalize_delta, eta, lamda=lamda)


def test_toy_script_reaches_the_clip_the_floors_and_episode_ends():
    script = toy_script()
    reference = SourceReference([g.shape for g in script[0][0]], 0.05, True)
    params = [np.zeros(g.shape) for g in script[0][0]]
    records = [reference.step(g, d, params, reset=r) for g, d, r in script]
    assert records[500]["clipped"] and sum(r["clipped"] for r in records) == 1
    assert records[0]["step"] == 0.05 / 1e-8, "the step floor is active at the zero gradient"
    assert math.isclose(records[0]["processed"], 1e-14 / 1e-12), "the delta scale floor is active"


@pytest.mark.parametrize("lambdas", LAMBDA_CASES, ids=LAMBDA_IDS)
def test_learner_follows_the_reference_on_the_real_network_with_autograd(lambdas):
    """Each head against a reference built with its own lambda: a split pair checks that neither head borrows the other's."""
    assert learner_agrees(trial, lambdas=lambdas)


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
    "critic_scales_delta": ('args.eta_value, normalize_delta=False,', 'args.eta_value, normalize_delta=True,'),
    "actor_keeps_delta": ('args.eta_actor, normalize_delta=True,', 'args.eta_actor, normalize_delta=False,'),
    "no_entropy": ("ENTROPY_TAU = 0.01", "ENTROPY_TAU = 0.0"),
    "entropy_ignores_sign": ("self.tau, torch.sign(delta), self.k)", "self.tau, torch.ones_like(delta), self.k)"),
    "learner_cotangent_ignores_k": ("self.tau, torch.sign(delta), self.k)", "self.tau, torch.sign(delta), 1.0)"),
    "actor_lambda_default": ("trace_lambda_actor: float = 0.8", "trace_lambda_actor: float = 0.9"),
    "critic_lambda_default": ("trace_lambda_critic: float = 0.8", "trace_lambda_critic: float = 0.9"),
    "actor_head_gets_critic_decay": ('decay=self.decays["actor"])', 'decay=self.decays["critic"])'),
    "critic_head_gets_actor_decay": ('decay=self.decays["critic"]),', 'decay=self.decays["actor"]),'),
    "decays_swapped": ('"critic": GAMMA * args.trace_lambda_critic, "actor": GAMMA * args.trace_lambda_actor',
                       '"critic": GAMMA * args.trace_lambda_actor, "actor": GAMMA * args.trace_lambda_critic'),
    "decay_drops_gamma": ('"critic": GAMMA * args.trace_lambda_critic,', '"critic": args.trace_lambda_critic,'),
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
    """Caught at the defaults or at a split pair: at equal lambdas a swap of the two heads' decays is invisible by design."""
    module = load_mutant(*LEARNER_MUTATIONS[name])
    assert not all(learner_agrees(module, lambdas=lambdas) for lambdas in LAMBDA_CASES), name


# --- Formula pieces stated directly. ------------------------------------------------------------------------------------
def scalar(value):
    return torch.tensor(value, device=DEVICE, dtype=torch.float64)


def small_head(normalize_delta=False, eta=0.5):
    return trial.IntentionalHead([torch.zeros(3, device=DEVICE, dtype=torch.float64)], eta, normalize_delta, decay=DECAY)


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
    holder = SimpleNamespace(agent=agent, learner=learner, runner=None, diagnostics=None, envs=None, obs_norm=obs_norm,
                             rew_norm=rew_norm, args=args)
    trial.save_checkpoint(path, holder, 8, 1.0)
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
    # Not from the file: tapes are a forward of the saved weights at the current state, and that is what a loader must do.
    with torch.no_grad():
        for label in trial.LABELS:
            fresh._advance_network(label, learner.tapes["critic"]["first_in"])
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
        hand = net.vjp(tape, trial.actor_cotangent(tape["y"], native, tau, torch.tensor(sign, device=DEVICE, dtype=x.dtype), K))
    y = net.tape(x)["y"]
    a, b = reference_concentrations(y)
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


# --- First-step parity with S0: everything unrelated to the optimizer, at k=1, which is S0's head. -----------------------
def s0_learner(dtype=torch.float32):
    torch.manual_seed(1)
    args = s0.Args(compile=False)
    agent = s0.Agent(spaces(), args).to(DEVICE, dtype=dtype)
    agent.normalize_matrices()
    return agent, s0.StreamLearner(agent, args)


def test_first_step_parity_with_s0_is_bitwise_outside_the_optimizer():
    other_agent, other = s0_learner()
    agent, _ = built(dtype=torch.float32)
    learner = trial.StreamLearner(agent, trial.Args(compile=False, concentration_k=1.0))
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


def run_scripted(module, monkeypatch, directory, compile_flag, steps=6, **extra):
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
                            diag_interval_steps=3, diag_window=1, **extra))
    return env, staged, next((Path(directory) / "runs").iterdir())


@pytest.mark.parametrize("compile_flag", (False, True), ids=("eager", "captured"))
def test_main_first_step_matches_s0_and_later_steps_do_not(compile_flag, tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    env_a, staged_a, _ = run_scripted(s0, monkeypatch, tmp_path / "a", compile_flag)
    env_b, staged_b, run_b = run_scripted(trial, monkeypatch, tmp_path / "b", compile_flag, concentration_k=1.0)
    assert np.array_equal(env_a.actions[0], env_b.actions[0]), "the first action comes from identical init and sampler"
    for left, right in zip(staged_a[0], staged_b[0]):
        assert np.array_equal(left, right)
    assert not np.array_equal(env_a.actions[1], env_b.actions[1]), "the optimizers do differ after the first update"
    saved = torch.load(run_b / "final_state.pt", weights_only=False)
    assert saved["optimizer"]["actor"]["t_step"].item() == 6
    assert saved["optimizer"]["critic"]["t_step"].item() == 6


# --- Retraction-aware functional change, on real updates. ---------------------------------------------------------------
def advanced_learner(steps=6, dtype=torch.float64, module=trial, **extra):
    agent, args = built(dtype=dtype, module=module, **extra)
    learner = module.StreamLearner(agent, args)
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
    old = Beta(*reference_concentrations(y_actor))
    new = Beta(*reference_concentrations(y_new))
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


def aggregate_gaps(module, lambdas):
    """Each head's logged aggregate against the sampled Eq. 9 by hand with that head's own decay, as relative gaps."""
    lambda_actor, lambda_critic = lambdas_of(lambdas)
    agent, learner, items = advanced_learner(module=module, **(lambdas or {}))
    diagnostics = module.BoundDiagnostics(learner)
    first, second, third = items
    zero = torch.zeros_like(first.done)
    x_first = learner.tapes["critic"]["first_in"].clone()
    diagnostics.measure(first.x_transition, first.native, first.reward, first.terminated, False)
    step_with(learner, SimpleNamespace(**{**vars(first), "done": zero, "terminated": zero}))
    x_second = learner.tapes["critic"]["first_in"].clone()
    row = diagnostics.evaluate(second.x_transition, second.native, second.reward, second.terminated)
    with torch.no_grad():
        old = [agent.critic.tape(x)["y"].sum() for x in (x_first, x_second)]
        log_old = [trial.beta_log_prob(agent.actor.tape(x)["y"], n, K).sum() for x, n in ((x_first, first.native), (x_second, second.native))]
    recorded = {}
    step_with(learner, second, observer=lambda delta, plans: recorded.update(plans))
    with torch.no_grad():
        new = [agent.critic.tape(x)["y"].sum() for x in (x_first, x_second)]
        log_new = [trial.beta_log_prob(agent.actor.tape(x)["y"], n, K).sum() for x, n in ((x_first, first.native), (x_second, second.native))]
    critic = (0.99 * lambda_critic * (new[0] - old[0]).square() + (new[1] - old[1]).square()).sqrt()
    critic = critic / (0.5 * recorded["critic"]["processed_delta"].abs())
    actor = (0.99 * lambda_actor * (log_new[0] - log_old[0]).square() + (log_new[1] - log_old[1]).square()).sqrt()
    actor = actor / (0.05 * recorded["actor"]["processed_delta"].abs())
    gaps = {"critic": ((row["functional/critic_aggregate_over_intended"] - critic).abs() / critic.abs()).item(),
            "actor": ((row["functional/actor_aggregate_over_intended"] - actor).abs() / actor.abs()).item()}
    assert len(diagnostics.history) == 1
    diagnostics.measure(third.x_transition, third.native, third.reward, third.terminated, True)
    assert len(diagnostics.history) == 0
    assert all(torch.isfinite(value) for value in diagnostics.flush().values())
    return gaps


@pytest.mark.parametrize("lambdas", LAMBDA_CASES, ids=LAMBDA_IDS)
def test_aggregate_is_the_sampled_eq9_over_past_states_and_ends_with_the_episode(lambdas):
    gaps = aggregate_gaps(trial, lambdas)
    assert gaps["critic"] < 1e-9 and gaps["actor"] < 1e-8, gaps


@pytest.mark.parametrize("old,new", (
    ("weights = head.decay ** torch.arange", 'weights = self.learner.decays["actor"] ** torch.arange'),
    ("weights = head.decay ** torch.arange", 'weights = self.learner.decays["critic"] ** torch.arange'),
), ids=("weights_use_actor_decay", "weights_use_critic_decay"))
def test_aggregate_weights_borrowed_from_the_other_head_are_caught(old, new):
    """At equal lambdas the mutant is exact; one of the split pairs must expose it."""
    module = load_mutant(old, new)
    assert max(aggregate_gaps(module, None).values()) < 1e-8
    assert any(max(aggregate_gaps(module, lambdas).values()) > 1e-6 for lambdas in LAMBDA_CASES[1:])


@pytest.mark.parametrize("lambdas", (None, SPLIT), ids=("default", "split"))
def test_diagnostics_leave_the_trajectory_bitwise_identical_eager(lambdas):
    """160 steps, 142 after the last end, so the history fills at either length: 31 past states by default, 120 split."""
    states = []
    for diagnosing in (False, True):
        agent, args = built(dtype=torch.float32, **(lambdas or {}))
        learner = trial.StreamLearner(agent, args)
        transitions = fixed_transitions(160, torch.float32)  # Reseeds, so it comes before the RNG snapshot.
        torch.manual_seed(77)
        learner.begin(observations(1, torch.float32))
        diagnostics = trial.BoundDiagnostics(learner)
        rng_before = torch.cuda.get_rng_state()
        for item in transitions:
            if diagnosing:
                diagnostics.measure(item.x_transition, item.native, item.reward, item.terminated, bool(item.done.item()))
            step_with(learner, item)
        assert torch.equal(rng_before, torch.cuda.get_rng_state())
        if diagnosing:
            assert len(diagnostics.history) == diagnostics.history.maxlen == (31 if lambdas is None else 120)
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


@pytest.mark.parametrize("lambdas", (None, SPLIT), ids=("default", "split"))
def test_diagnostics_leave_the_captured_path_bitwise_identical(lambdas):
    states = []
    for diagnosing in (False, True):
        agent, args = built(dtype=torch.float32, **(lambdas or {}))
        learner = trial.StreamLearner(agent, args)
        runner = trial.StepRunner(learner, "captured", 64)
        torch.manual_seed(77)
        runner.begin(observations(1, torch.float32).cpu().numpy())
        diagnostics = trial.BoundDiagnostics(learner)
        for item in fixed_transitions(160, torch.float32):
            staged(runner, item)
            if diagnosing:
                diagnostics.measure(item.x_transition, item.native, item.reward, item.terminated, bool(item.done.item()))
            runner.step()
        if diagnosing:
            assert len(diagnostics.history) == diagnostics.history.maxlen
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
    assert args.concentration_k == K and args.total_timesteps == 8000000
    assert args.exp_name == "ppo_continuous_action_sepclip_stream_intentional_lambda_v4"
    assert (trial.GAMMA, trial.ENTROPY_TAU, trial.HISTORY_FLOOR) == (0.99, 0.01, 6e-4)
    assert (args.trace_lambda_actor, args.trace_lambda_critic) == (0.8, 0.8)
    assert not hasattr(trial, "TRACE_LAMBDA") and not hasattr(trial, "HISTORY"), "the lambdas live only in Args"
    assert (trial.RMS_BETA, trial.RMS_EPS, trial.STEP_FLOOR) == (0.999, 1e-8, 1e-8)
    assert (trial.CLIP_MULT, trial.CLIP_BETA, trial.NORM_BETA, trial.NORM_FLOOR) == (20.0, 0.9998, 0.9998, 1e-12)
    assert args.num_envs == 1 and args.compile and args.compile_mode == "reduce-overhead" and args.env_threads == 2
    assert args.env_id == "HalfCheetah-v4" and args.seed == 1 and args.diag_interval_steps == 131072
    for gone in ("gamma", "trace_lambda", "entropy_tau", "alpha", "kappa_value", "kappa_policy", "history"):
        assert not hasattr(args, gone), gone


@pytest.mark.parametrize("change", (dict(num_envs=16), dict(compile_mode="max-autotune"), dict(cuda=False), dict(eta_actor=0.0),
                                    dict(concentration_k=0.0), dict(concentration_k=-1.0), dict(concentration_k=math.nan),
                                    dict(concentration_k=math.inf), dict(trace_lambda_actor=0.0), dict(trace_lambda_actor=1.0),
                                    dict(trace_lambda_actor=-0.5), dict(trace_lambda_actor=math.nan), dict(trace_lambda_critic=0.0),
                                    dict(trace_lambda_critic=1.0), dict(trace_lambda_critic=1.5), dict(trace_lambda_critic=math.nan)))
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


# --------------------------------------------------------------- continuation: exact resume; v1, v2 and v3 files refused


from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from cleanrl.stream_intentional import ppo_continuous_action_sepclip_stream_intentional_v1 as frozen_v1

SEGMENT_STEPS = 2048


def resume_args(path, **overrides):
    values = dict(exp_name="resume_test", resume_from=str(path), log_interval_steps=512, diag_interval_steps=512,
                  diag_window=16, env_threads=1)
    values.update(overrides)
    return trial.validate_args(trial.Args(**values))


def series_of(run_dir, tag):
    accumulator = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    if tag not in accumulator.Tags()["scalars"]:
        return []
    return [(event.step, event.value) for event in accumulator.Scalars(tag)]


def only_run(root, exp_name):
    runs = list((Path(root) / "runs").glob(f"*__{exp_name}__*"))
    assert len(runs) == 1, runs
    return runs[0]


def real_final_state(module, root, steps):
    """A real file from a real main."""
    previous = os.getcwd()
    os.chdir(root)
    try:
        module.main(module.validate_args(module.Args(
            exp_name="source", total_timesteps=steps, log_interval_steps=512, diag_interval_steps=512, diag_window=16,
            env_threads=1)))
    finally:
        os.chdir(previous)
    return only_run(root, "source") / "final_state.pt"


@pytest.fixture(scope="module")
def v4_final_state(tmp_path_factory):
    return real_final_state(trial, tmp_path_factory.mktemp("v4"), SEGMENT_STEPS)


@pytest.fixture(scope="module", params=("v1", "v2", "v3"))
def foreign_final_state(request, tmp_path_factory):
    module = {"v1": frozen_v1, "v2": frozen_v2, "v3": frozen_v3}[request.param]
    return request.param, real_final_state(module, tmp_path_factory.mktemp(request.param), 512)


def test_every_piece_of_learner_state_is_accounted_for(v4_final_state):
    """Saved or listed: nothing a learner holds may be silently re-initialized on resume."""
    state = torch.load(v4_final_state, map_location="cpu", weights_only=False)
    assert trial.CHECKPOINT_KEYS == set(state)
    assert set(state["optimizer"]["actor"]) == set(trial.IntentionalHead.STATE)
    assert set(state["reward_norm"]) == set(trial.REWARD_NORM_STATE)
    assert set(state["obs_norm"]) == set(trial.OBS_NORM_STATE)
    assert state["args"]["concentration_k"] == K
    assert (state["args"]["trace_lambda_actor"], state["args"]["trace_lambda_critic"]) == (0.8, 0.8)
    args = trial.Args(resume_from=str(v4_final_state), env_threads=1, log_interval_steps=512)
    trainer = trial.Trainer(trial.validate_args(args), "audit")
    try:
        held = {id(t) for label in ("actor", "critic") for t in (*getattr(trainer.agent, label).parameters(),
                                                                 *trainer.learner.heads[label].state_tensors())}
        tape_tensors = [t for label in ("actor", "critic") for t in trainer.learner.tapes[label].values()]
        # The learner's mutable tensors are exactly parameters, head state and tapes, all three saved.
        assert {id(t) for t in trainer.learner.state_tensors()} == held | {id(t) for t in tape_tensors}
        for label in ("actor", "critic"):
            assert set(state["midstream"]["tapes"][label]) == set(trainer.learner.tapes[label])
    finally:
        trainer.envs.close()


def test_resume_restores_every_field_exactly_and_leaves_the_file_alone(v4_final_state):
    before = v4_final_state.read_bytes()
    state = torch.load(v4_final_state, map_location="cpu", weights_only=False)
    midstream = state["midstream"]
    trainer = trial.Trainer(resume_args(v4_final_state), "exact_fields")
    try:
        trainer.start()
        assert trainer.resume_kind == "v4_exact" and trainer.global_step == state["global_step"]
        for label in ("actor", "critic"):
            for name, value in getattr(trainer.agent, label).state_dict().items():
                assert torch.equal(value.cpu(), state[label][name]), name
            head = trainer.learner.heads[label]
            for name in trial.IntentionalHead.STATE:
                assert torch.equal(getattr(head, name).cpu(), state["optimizer"][label][name]), name
            assert head.trace.any(), "mid-episode: eligibility is carried, not reset"
            for name, value in trainer.learner.tapes[label].items():
                assert torch.equal(value.cpu(), midstream["tapes"][label][name]), name
        assert state["reward_norm"]["returns"][0] != 0.0
        for name in trial.REWARD_NORM_STATE:
            assert np.array_equal(getattr(trainer.rew_norm, name), state["reward_norm"][name]), name
        for name in trial.OBS_NORM_STATE:
            assert np.array_equal(getattr(trainer.obs_norm, name), state["obs_norm"][name]), name
        assert trainer.sampler.bit_generator.state == midstream["sampler"]
        assert np.array_equal(trainer.logits, midstream["logits"]) and trainer.logits is trainer.runner.logits
        data = trainer.envs._bases[0].data
        assert np.array_equal(data.qpos, midstream["env"]["qpos"]) and np.array_equal(data.qvel, midstream["env"]["qvel"])
    finally:
        trainer.envs.close()
    assert v4_final_state.read_bytes() == before


def test_checkpoint_logits_are_the_samplers_and_its_tape_is_raw_y(v4_final_state):
    """The two values must not be swapped: logits go to the kernel as they are, and y is what the next cotangent reads."""
    state = torch.load(v4_final_state, map_location="cpu", weights_only=False)
    logits, y = state["midstream"]["logits"], state["midstream"]["tapes"]["actor"]["y"]
    assert not np.array_equal(logits, y.numpy())
    host = trial.make_beta_sampler(1, A, -np.ones(A, dtype=np.float32), np.ones(A, dtype=np.float32))
    assert host.fused
    assert worst_ulps(host._graph.concentration(logits), reference_concentrations(y)) <= HOST_GRAPH_ULPS


@pytest.mark.parametrize("compile_step", [False, True])
def test_restored_state_reaches_the_step_graph(v4_final_state, compile_step):
    """In-place restoration: the first update after resume moves the restored statistics, in eager and captured alike."""
    state = torch.load(v4_final_state, map_location="cpu", weights_only=False)
    trainer = trial.Trainer(resume_args(v4_final_state, compile=compile_step), "reach")
    try:
        trainer.start()
        trainer.transition()
        for label in ("actor", "critic"):
            head = trainer.learner.heads[label]
            assert int(head.t_step) == state["global_step"] + 1
            assert int(head.clip_t) == state["global_step"] + 1
            saved = state["optimizer"][label]["sigma"].to(head.sigma.device)
            assert (head.sigma - saved).abs() / saved < 0.5  # Continues from the saved sigma; a zero restart would fail this.
    finally:
        trainer.envs.close()


def test_reward_accumulator_behaviour_on_ordinary_dones():
    """Pins what the stream normalizer really does: truncation (HalfCheetah's only done) keeps `returns`; termination discards
    the past in that same step's update."""
    norm = trial.VectorRewardNorm(1, trial.GAMMA)
    norm.normalize(np.array([2.0]), np.array([False]))
    assert norm.returns[0] == 2.0
    norm.normalize(np.array([1.0]), np.array([False]))  # A truncating step looks like this: terminated stays False.
    assert norm.returns[0] == pytest.approx(2.0 * trial.GAMMA + 1.0)
    norm.normalize(np.array([5.0]), np.array([True]))
    assert norm.returns[0] == 5.0
    norm.normalize(np.array([1.0]), np.array([False]))
    assert norm.returns[0] == pytest.approx(5.0 * trial.GAMMA + 1.0)


def test_first_reward_after_resume_continues_the_accumulator(v4_final_state):
    state = torch.load(v4_final_state, map_location="cpu", weights_only=False)
    trainer = trial.Trainer(resume_args(v4_final_state), "accumulator")
    try:
        trainer.start()
        rewards = []
        original = trainer.rew_norm.normalize
        trainer.rew_norm.normalize = lambda raw, terms: (rewards.append(float(raw[0])), original(raw, terms))[1]
        trainer.transition()
        assert trainer.rew_norm.returns[0] == pytest.approx(state["reward_norm"]["returns"][0] * trial.GAMMA + rewards[0], rel=1e-12)
        assert trainer.rew_norm.counts[0] == state["reward_norm"]["counts"][0] + 1.0
    finally:
        trainer.envs.close()


@pytest.mark.parametrize("name,value", [("env_id", "Hopper-v4"), ("seed", 2), ("eta_actor", 0.1), ("eta_value", 0.1),
                                        ("concentration_k", 1.0), ("concentration_k", 8.0), ("trace_lambda_actor", 0.95),
                                        ("trace_lambda_critic", 0.95), ("trace_lambda_actor", 0.8000001)])
def test_a_checkpoint_of_another_run_is_refused(v4_final_state, name, value):
    with pytest.raises(ValueError, match=name):
        trial.load_checkpoint(str(v4_final_state), resume_args(v4_final_state, **{name: value}))


def test_k_mismatch_on_resume_raises_before_any_training_state_exists(v4_final_state, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="concentration_k"):
        trial.Trainer(resume_args(v4_final_state, concentration_k=2.0), "mismatch")
    with pytest.raises(ValueError, match="concentration_k"):
        trial.main(resume_args(v4_final_state, concentration_k=2.0, exp_name="mismatch_main"))


@pytest.mark.parametrize("k", (K, 1.0), ids=("default_k", "k_one"))
def test_v1_v2_and_v3_checkpoints_are_refused(foreign_final_state, k, tmp_path, monkeypatch):
    """Real files. A v3 file at k=4 is v4's rule at the default lambdas, but the file does not say so and a guess is not a resume."""
    version, path = foreign_final_state
    assert "trace_lambda_actor" not in torch.load(path, map_location="cpu", weights_only=False)["args"]
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="missing" if version == "v1" else "not a v4 checkpoint"):
        trial.Trainer(resume_args(path, concentration_k=k), "foreign")
    assert not (tmp_path / "runs").exists(), "refused before any run directory exists"


def test_a_v4_checkpoint_missing_a_lambda_key_is_refused(v4_final_state, tmp_path):
    """The v4 marker is the actor key, but a file without either lambda must not resume."""
    state = torch.load(v4_final_state, map_location="cpu", weights_only=False)
    for missing in ("trace_lambda_actor", "trace_lambda_critic"):
        damaged = copy.deepcopy(state)
        del damaged["args"][missing]
        path = tmp_path / f"no_{missing}.pt"
        torch.save(damaged, path)
        with pytest.raises((ValueError, KeyError)):
            trial.load_checkpoint(str(path), resume_args(path))


@pytest.mark.parametrize("override", (dict(trace_lambda_actor=0.95), dict(trace_lambda_critic=0.95), SPLIT),
                         ids=("actor", "critic", "both_split"))
def test_lambda_mismatch_on_resume_raises_before_any_training_state_exists(v4_final_state, tmp_path, monkeypatch, override):
    monkeypatch.chdir(tmp_path)
    name = "trace_lambda_actor" if "trace_lambda_actor" in override and override["trace_lambda_actor"] != 0.8 else "trace_lambda_critic"
    with pytest.raises(ValueError, match=name):
        trial.Trainer(resume_args(v4_final_state, **override), "mismatch")
    assert not (tmp_path / "runs").exists()
    with pytest.raises(ValueError, match=name):
        trial.main(resume_args(v4_final_state, exp_name="mismatch_main", **override))


def test_a_checkpoint_without_midstream_is_refused(v4_final_state, tmp_path):
    """Off the native backend `midstream` is None. v2 quietly took this as a boundary; here it has nowhere to go."""
    state = torch.load(v4_final_state, map_location="cpu", weights_only=False)
    state["midstream"] = None
    path = tmp_path / "no_midstream.pt"
    torch.save(state, path)
    with pytest.raises(ValueError, match="midstream"):
        trial.load_checkpoint(str(path), resume_args(path))


def test_a_corrupt_counter_is_refused(v4_final_state, tmp_path):
    state = torch.load(v4_final_state, map_location="cpu", weights_only=False)
    state["optimizer"]["actor"]["t_step"] += 1
    path = tmp_path / "bad.pt"
    torch.save(state, path)
    with pytest.raises(ValueError, match="t_step"):
        trial.load_checkpoint(str(path), resume_args(path))


def test_main_continues_a_v4_run_at_the_correct_step(v4_final_state, tmp_path, monkeypatch):
    """Real main: captured, logs from the saved step under a new run dir, budget honoured, and one compile only."""
    monkeypatch.chdir(tmp_path)
    compiles = []
    real_compile = torch.compile
    monkeypatch.setattr(torch, "compile", lambda *a, **k: (compiles.append(a), real_compile(*a, **k))[1])
    trial.main(resume_args(v4_final_state, exp_name="continued", total_timesteps=SEGMENT_STEPS + 700))
    assert len(compiles) == 1
    run = only_run(tmp_path, "continued")
    sps = series_of(run, "charts/SPS")
    assert sps and sps[0][0] > SEGMENT_STEPS and sps[-1][0] == SEGMENT_STEPS + 700
    assert all(step > SEGMENT_STEPS for step, _ in series_of(run, "stream/delta_mean"))
    # 2748 steps sit inside the third 1000-step episode, so no return is due: the resume itself must not end one.
    assert series_of(run, "charts/episodic_return") == []
    assert series_of(run, "resume/from_global_step") == [(SEGMENT_STEPS, SEGMENT_STEPS)]
    wall = series_of(run, "charts/training_wall_s")
    prior = torch.load(v4_final_state, map_location="cpu", weights_only=False)["training_wall_s"]
    assert 0.0 < prior < wall[0][1] and wall == sorted(wall)
    state = torch.load(run / "final_state.pt", map_location="cpu", weights_only=False)
    assert state["global_step"] == SEGMENT_STEPS + 700 and state["midstream"] is not None
    assert state["training_wall_s"] >= wall[-1][1]


def test_budget_is_total_across_segments(v4_final_state, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    trial.main(resume_args(v4_final_state, exp_name="spent", total_timesteps=SEGMENT_STEPS))
    run = only_run(tmp_path, "spent")
    assert series_of(run, "charts/SPS") == []
    assert torch.load(run / "final_state.pt", map_location="cpu", weights_only=False)["global_step"] == SEGMENT_STEPS


def test_a_failed_checkpoint_write_leaves_the_previous_file(tmp_path, monkeypatch):
    path = tmp_path / "state.pt"
    torch.save({"generation": 1}, path)

    def dies(payload, handle):
        handle.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", dies)
    with pytest.raises(OSError):
        trial.atomic_torch_save({"generation": 2}, str(path))
    monkeypatch.undo()
    assert torch.load(path)["generation"] == 1
    assert [p.name for p in tmp_path.iterdir()] == ["state.pt"]


def run_exact(tmp_path, dtype, compile_step, total, cut=None, **extra):
    """Drive the real Trainer with the real env. With `cut`, checkpoint there and continue in a new Trainer, as a new process would."""
    args = dict(exp_name="exact", compile=compile_step, log_interval_steps=512, diag_interval_steps=512, diag_window=16,
                env_threads=1, **extra)
    trainer = trial.Trainer(trial.validate_args(trial.Args(**args)), "exact", dtype=dtype)
    trainer.start()
    trace = []

    def advance(until):
        while trainer.global_step < until:
            infos = trainer.transition()
            trace.append((trainer.logits.copy(), infos.get("final_info") is not None))
            if trainer.global_step % 512 == 0:  # As main's log flush does.
                trainer.runner.ring_index.zero_()
                if trainer.diagnostics is not None:
                    trainer.diagnostics.flush()
    try:
        if cut is None:
            advance(total)
        else:
            advance(cut)
            trainer.runner.ring_index.zero_()
            if trainer.diagnostics is not None:
                trainer.diagnostics.flush()
            path = tmp_path / f"cut_{dtype}_{compile_step}.pt"
            trial.save_checkpoint(str(path), trainer, trainer.global_step, 1.0)
            trainer.envs.close()
            trainer = trial.Trainer(trial.validate_args(trial.Args(**args, resume_from=str(path))), "exact", dtype=dtype)
            trainer.start()
            assert trainer.resume_kind == "v4_exact"
            advance(total)
        snapshot = dict(
            learner=[t.detach().cpu().clone() for t in trainer.learner.state_tensors()],
            qpos=trainer.envs._bases[0].data.qpos.copy(), qvel=trainer.envs._bases[0].data.qvel.copy(),
            sim_time=trainer.envs._bases[0].data.time, sampler=trainer.sampler.bit_generator.state,
            obs=[getattr(trainer.obs_norm, n).copy() for n in trial.OBS_NORM_STATE],
            rew=[getattr(trainer.rew_norm, n).copy() for n in trial.REWARD_NORM_STATE],
            episode=(trainer.envs._episode_returns.copy(), trainer.envs._episode_lengths.copy()), trace=trace)
    finally:
        trainer.envs.close()
    return snapshot


# Spans the cut and an episode boundary, so env RNG, truncation and trace clearing all cross it.
@pytest.mark.parametrize("dtype,compile_step,lambdas", [(torch.float64, False, None), (torch.float32, True, None),
                                                        (torch.float32, True, SPLIT)],
                         ids=["fp64_eager", "fp32_captured", "fp32_captured_split"])
def test_exact_resume_is_continuous_with_an_uninterrupted_run(tmp_path, capsys, dtype, compile_step, lambdas):
    total, cut = 1100, 700
    whole = run_exact(tmp_path, dtype, compile_step, total, **(lambdas or {}))
    joined = run_exact(tmp_path, dtype, compile_step, total, cut=cut, **(lambdas or {}))
    assert np.array_equal(whole["qpos"], joined["qpos"]) and np.array_equal(whole["qvel"], joined["qvel"])
    assert whole["sim_time"] == joined["sim_time"] and whole["sampler"] == joined["sampler"]
    for left, right in zip(whole["obs"] + whole["rew"], joined["obs"] + joined["rew"]):
        assert np.array_equal(left, right)
    assert np.array_equal(whole["episode"][0], joined["episode"][0]) and np.array_equal(whole["episode"][1], joined["episode"][1])
    gaps = [(a.to(torch.float64) - b.to(torch.float64)).abs().max().item() for a, b in zip(whole["learner"], joined["learner"]) if a.numel()]
    logit_gap = max(np.abs(a[0] - b[0]).max() for a, b in zip(whole["trace"], joined["trace"]))
    with capsys.disabled():
        print(f"\n[resume-gap] {dtype} compile={compile_step}: max state gap {max(gaps):.3e}; max logit gap {logit_gap:.3e} "
              f"over {total} steps with a cut at {cut}; {sum(flag for _, flag in whole['trace'])} episode boundary")
    assert sum(flag for _, flag in whole["trace"]) == 1
    assert max(gaps) == 0.0 and logit_gap == 0.0


def test_fp64_kl_diagnostic_is_nonnegative_on_a_real_stream(tmp_path):
    args = trial.validate_args(trial.Args(exp_name="kl", compile=True, log_interval_steps=512, diag_interval_steps=512,
                                          diag_window=256, env_threads=1))
    trainer = trial.Trainer(args, "kl")
    trainer.start()
    try:
        for _ in range(256):
            trainer.transition()
        kls = torch.stack([row["bound/policy_kl"] for row in trainer.diagnostics.rows])
        assert len(trainer.diagnostics.rows) == 256
        assert kls.min() >= 0.0
        assert kls.dtype == torch.float32
    finally:
        trainer.envs.close()


# Each is state the continuation needs: dropping it must show up, or the bitwise test above proves nothing.
@pytest.mark.parametrize("dropped", ["sampler", "np_random", "tapes", "logits", "logits_as_raw_y"])
def test_exact_resume_test_detects_each_dropped_field(tmp_path, monkeypatch, dropped):
    whole = run_exact(tmp_path, torch.float32, True, 1100)
    real_load = trial.load_checkpoint

    def damaged(path, args):
        state = real_load(path, args)
        rng = np.random.default_rng(99)
        midstream = state["midstream"]
        if dropped == "sampler":
            midstream["sampler"] = rng.bit_generator.state
        elif dropped == "np_random":
            midstream["env"]["np_random"] = rng.bit_generator.state
        elif dropped == "tapes":
            midstream["tapes"]["critic"]["y"] = midstream["tapes"]["critic"]["y"] + 1.0
        elif dropped == "logits":
            midstream["logits"] = midstream["logits"] + 0.5
        else:
            midstream["logits"] = midstream["tapes"]["actor"]["y"].numpy()
        return state

    monkeypatch.setattr(trial, "load_checkpoint", damaged)
    joined = run_exact(tmp_path, torch.float32, True, 1100, cut=700)
    assert any(not torch.equal(a, b) for a, b in zip(whole["learner"], joined["learner"]))


# Newton usually lands on the same bits from either start: zeroing reached the state at 13 of 143 cuts in
# benchmarks/sepclip_stream_intentional_v2/results/warmstart_probe.json, so one cut cannot be the instrument. Scan them.
def test_restored_env_continues_bitwise_at_every_cut_and_needs_the_warmstart():
    args = trial.validate_args(trial.Args(exp_name="warmstart", env_threads=1))
    live, branch = trial.make_training_env(args, "warmstart"), trial.make_training_env(args, "warmstart")
    actions = np.random.default_rng(1).uniform(-1.0, 1.0, (960, 1, A)).astype(np.float32)

    def roll(envs, start):
        for action in actions[start:start + 40]:
            envs.step(action)
        data = envs._bases[0].data
        return data.qpos.copy(), data.qvel.copy(), data.qacc_warmstart.copy()

    try:
        live.reset(seed=1)
        branch.reset(seed=1)
        zeroing_seen = 0
        for t in range(920):
            live.step(actions[t])
            if t % 7:
                continue
            saved = trial.native_env_state(live)
            reference = roll(live, t + 1)
            trial.restore_native_env(branch, saved)
            for ours, theirs in zip(roll(branch, t + 1), reference, strict=True):
                assert np.array_equal(ours, theirs), t
            trial.restore_native_env(branch, {**saved, "qacc_warmstart": np.zeros_like(saved["qacc_warmstart"])})
            zeroing_seen += any(not np.array_equal(ours, theirs) for ours, theirs in zip(roll(branch, t + 1), reference))
            trial.restore_native_env(live, saved)
        assert zeroing_seen > 0
    finally:
        live.close()
        branch.close()


def source_optimizer_module():
    """The real optimizer.py, read-only, by path; nothing installed. Fails rather than skips when absent."""
    import importlib.util
    path = Path(__file__).resolve().parents[2] / "Intentional_RL" / "optimizer.py"
    assert path.exists(), path
    spec = importlib.util.spec_from_file_location("intentional_source_optimizer", path)
    module = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode, previous = True, sys.dont_write_bytecode
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def source_twin_step(agent, optimizers, x, x_transition, native, reward, terminated, done):
    """intentional_ac.py's update order on the same network with real autograd through a Beta, plus SepClip's retraction."""
    value = agent.critic.tape(x)["y"].sum()
    with torch.no_grad():
        bootstrap = agent.critic.tape(x_transition)["y"].sum()
    delta = reward + trial.GAMMA * bootstrap * (1.0 - terminated) - value
    alpha, beta = reference_concentrations(agent.actor.tape(x)["y"])
    dist = Beta(alpha, beta, validate_args=False)
    objective = dist.log_prob(native).sum() + trial.ENTROPY_TAU * dist.entropy().sum() * torch.sign(delta).item()
    for optimizer in optimizers.values():
        optimizer.zero_grad()
    value.backward()
    objective.backward()
    optimizers["actor"].step(delta.item(), reset=done)
    optimizers["critic"].step(delta.item(), reset=done)
    agent.normalize_matrices()
    return delta.item()


@pytest.mark.parametrize("dtype,compile_step,param_tolerance,lambdas",
                         [(torch.float64, False, 2e-11, None), (torch.float32, True, 1e-3, None),
                          (torch.float64, False, 2e-11, SPLIT)], ids=["fp64_eager", "fp32_captured", "fp64_eager_split"])
def test_differential_against_the_real_source_optimizer(capsys, dtype, compile_step, param_tolerance, lambdas):
    """1200 real HalfCheetah transitions spanning a truncation. FP64 is the rule; FP32 reports the rounding gap it runs at.
    The split case gives each source optimizer its own lamda, which is how intentional_ac.py would run two lambdas."""
    source = source_optimizer_module()
    lambda_actor, lambda_critic = lambdas_of(lambdas)
    args = trial.validate_args(trial.Args(exp_name="diff", compile=compile_step, diag_interval_steps=0, env_threads=1,
                                          **(lambdas or {})))
    trainer = trial.Trainer(args, "diff", dtype=dtype)
    trainer.start()
    try:
        twin = copy.deepcopy(trainer.agent)
        optimizers = {"actor": source.IntentionalOptimizerPolicy(twin.actor.parameters(), gamma=0.99, lamda=lambda_actor, eta=0.05),
                      "critic": source.IntentionalOptimizerValue(twin.critic.parameters(), gamma=0.99, lamda=lambda_critic,
                                                                 eta=0.5)}
        learner, runner = trainer.learner, trainer.runner
        x = learner.tapes["critic"]["first_in"].clone()
        logits = trainer.logits
        boundaries = 0
        for _ in range(1200):
            native, host = trainer.sample_actions(logits, trainer.sampler)
            raw, raw_reward, terms, truncs, infos = trainer.envs.step(host.reshape((1,) + trainer.agent.action_shape))
            reward, next_obs, transition = trial.normalize_transition(trainer.obs_norm, trainer.rew_norm, raw, raw_reward,
                                                                      terms, truncs, infos)
            done = bool(np.logical_or(terms, truncs)[0])
            boundaries += done
            source_twin_step(twin, optimizers, x, torch.as_tensor(transition.copy(), device=DEVICE, dtype=dtype),
                             torch.as_tensor(native.copy(), device=DEVICE, dtype=dtype),
                             torch.as_tensor(float(reward[0]), device=DEVICE, dtype=dtype),
                             torch.as_tensor(float(terms[0]), device=DEVICE, dtype=dtype), done)
            runner.stage(next_obs[0], transition[0], native[0], reward[0], float(terms[0]), float(done))
            logits = runner.step()
            x = torch.as_tensor(next_obs.copy(), device=DEVICE, dtype=dtype)
        assert boundaries == 1
        worst = 0.0
        for label in trial.LABELS:
            head, optimizer = learner.heads[label], optimizers[label]
            assert head.t_step.item() == optimizer.t_step and head.clip_t.item() == optimizer.clip_t
            assert head.norm_t.item() == optimizer.norm_t
            assert head.sigma.item() == pytest.approx(optimizer.sigma, rel=1e-3 if dtype == torch.float32 else 1e-9)
            assert head.clip_ema_sq.item() == pytest.approx(optimizer.clip_ema_sq, rel=1e-3 if dtype == torch.float32 else 1e-9)
            for ours, theirs in zip(learner.params[label], (p for _, p, _ in getattr(twin, label).blocks())):
                worst = max(worst, (ours - theirs).abs().max().item())
    finally:
        trainer.envs.close()
    with capsys.disabled():
        print(f"\n[source-differential] {dtype} compile={compile_step} lambdas={lambdas_of(lambdas)}: max parameter gap to the real optimizer {worst:.3e}")
    assert worst < param_tolerance


def test_fp32_captured_diagnostics_agree_with_fp64_on_the_same_state(capsys):
    """The production path's own functional/* and bound/* rows, against an FP64 copy of the state they were measured on."""
    args = trial.validate_args(trial.Args(exp_name="diag32", diag_interval_steps=512, diag_window=128, env_threads=1))
    trainer = trial.Trainer(args, "diag32")
    trainer.start()
    try:
        for _ in range(40):
            trainer.transition()
        assert trainer.runner._graph is not None
        learner = trainer.learner
        twin = copy.deepcopy(trainer.agent).double()
        twin_args = trial.Args(exp_name="diag32", env_threads=1)
        twin_learner = trial.StreamLearner(twin, twin_args)
        for label in trial.LABELS:
            head, other = learner.heads[label], twin_learner.heads[label]
            for name in trial.IntentionalHead.STATE:
                getattr(other, name).copy_(getattr(head, name))
            for name, value in learner.tapes[label].items():
                twin_learner.tapes[label][name].copy_(value)
        x = learner.tapes["critic"]["first_in"].clone()
        with torch.no_grad():
            for label in trial.LABELS:
                twin_learner._advance_network(label, x.double())
        native = torch.full((1, trainer.agent.action_dim), 0.4, device=DEVICE)
        reward, terminated = torch.tensor(0.5, device=DEVICE), torch.tensor(0.0, device=DEVICE)
        row = trial.BoundDiagnostics(learner).evaluate(x, native, reward, terminated)
        reference = trial.BoundDiagnostics(twin_learner).evaluate(x.double(), native.double(), reward.double(), terminated.double())
        worst = {}
        for name in ("functional/critic_preretraction_over_intended", "functional/actor_preretraction_over_intended",
                     "functional/critic_projected_over_intended", "functional/actor_projected_over_intended",
                     "functional/critic_over_intended", "bound/xi_first_order"):
            assert row[name].dtype == torch.float32 and torch.isfinite(row[name])
            worst[name] = abs(row[name].item() - reference[name].item()) / max(abs(reference[name].item()), 1e-6)
            assert worst[name] < 0.05, (name, row[name].item(), reference[name].item())
        assert row["bound/policy_kl"].item() >= 0.0
        assert row["bound/policy_kl"].item() == pytest.approx(reference["bound/policy_kl"].item(), rel=0.2, abs=1e-5)
        with capsys.disabled():
            print("\n[fp32-diagnostics] relative gap to FP64:", {k.split("/")[1]: f"{v:.1e}" for k, v in worst.items()})
    finally:
        trainer.envs.close()


def test_fp32_captured_tracks_fp32_eager_within_rounding(capsys):
    """The same real transitions through both, at FP32: they are not bitwise from step 1; the gap stays at rounding size."""
    args = trial.validate_args(trial.Args(exp_name="cap", diag_interval_steps=0, env_threads=1))
    captured = trial.Trainer(args, "cap")
    captured.start()
    try:
        agent = copy.deepcopy(captured.agent)
        learner = trial.StreamLearner(agent, args)
        eager = trial.StepRunner(learner, "eager", args.log_interval_steps)
        eager.begin(captured.learner.tapes["critic"]["first_in"].cpu().numpy())
        logits = captured.logits
        for _ in range(1100):
            native, host = captured.sample_actions(logits, captured.sampler)
            raw, raw_reward, terms, truncs, infos = captured.envs.step(host.reshape((1,) + agent.action_shape))
            reward, next_obs, transition = trial.normalize_transition(captured.obs_norm, captured.rew_norm, raw, raw_reward,
                                                                      terms, truncs, infos)
            done = float(np.logical_or(terms, truncs)[0])
            for runner in (captured.runner, eager):
                runner.stage(next_obs[0], transition[0], native[0], reward[0], float(terms[0]), done)
            logits = captured.runner.step()
            eager.step()
        gap = max((a - b).abs().max().item() for label in trial.LABELS
                  for a, b in zip(captured.learner.params[label], learner.params[label]))
    finally:
        captured.envs.close()
    with capsys.disabled():
        print(f"\n[captured-vs-eager] FP32 max parameter gap after 1100 real steps: {gap:.3e}")
    assert gap < 5e-4


# --- The concentration multiplier. -------------------------------------------------------------------------------------
# Host against graph, FP32, per concentration. With s = k softplus(y) and eps = 2^-24: `l = s + log(-expm1(-s))` carries an absolute
# error of order eps * (|s| + |log(1 - exp(-s))| + 2), and softplus(l) passes it on multiplied by sigmoid(l) = 1 - exp(-s) <= 1.
# Small s: error of order s |log s| eps <= 0.37 eps, below one ulp of alpha ~ 1. Large s: about one ulp of s from each of the sum and
# the kernel's softplus, and alpha ~ s has the same ulp. Rounding `1 + softplus` on either side adds a half ulp each, so about 3 ulp
# of alpha is the expected worst case. 4 leaves one for libm and CUDA, whose expm1 and log are not correctly rounded.
HOST_GRAPH_ULPS = 4
Y_EXTREMES = (-1e38, -1e4, -200.0, -104.0, -90.0, -88.0, -50.0, -30.0, -20.0, -17.0, -10.0, -5.0, -1.0, -1e-3, 0.0, 1e-3, 1.0, 5.0, 10.0,
              19.9, 20.0, 20.1, 21.0, 22.0, 23.0, 25.0, 50.0, 89.0, 100.0, 1e3, 1e6, 1e30, 8e37)


def worst_ulps(host, graph):
    """Largest |host - graph| over both concentrations, in FP32 ulps of the graph value; equal infinities count as zero."""
    worst = 0.0
    for left, right in zip(host, graph):
        right = right.detach().cpu().numpy()
        assert left.dtype == np.float32 and right.dtype == np.float32 and not np.isnan(left).any() and not np.isnan(right).any()
        finite = np.isfinite(right)
        assert np.array_equal(left[~finite], right[~finite])
        difference = np.abs(left[finite].astype(np.float64) - right[finite].astype(np.float64))
        worst = max(worst, float((difference / np.spacing(right[finite])).max(initial=0.0)))
    return worst


def y_grid():
    """FP32, rows of 2 A: the extremes, then a dense sweep across softplus's whole transition."""
    extremes = torch.tensor(Y_EXTREMES, dtype=torch.float32, device=DEVICE)
    dense = torch.linspace(-120.0, 120.0, 2 ** 18, dtype=torch.float32, device=DEVICE)
    near = torch.linspace(-6.0, 6.0, 2 ** 18, dtype=torch.float32, device=DEVICE)
    y = torch.cat((extremes, dense, near))
    padding = torch.zeros(-y.numel() % (2 * A), dtype=torch.float32, device=DEVICE)
    return torch.cat((y, padding)).reshape(-1, 2 * A)


def host_concentrations(module, y, k):
    sampler = module.make_beta_sampler(y.shape[0], A, -np.ones(A, dtype=np.float32), np.ones(A, dtype=np.float32))
    assert sampler.fused and sampler.fallback_reason is None
    return sampler._graph.concentration(module.sampler_logits(y, k).cpu().numpy())


def host_graph_agree(module, k):
    y = y_grid()
    return worst_ulps(host_concentrations(module, y, k), reference_concentrations(y, k)) <= HOST_GRAPH_ULPS


@pytest.mark.parametrize("k", (K, 1.0, 2.5, 0.25, 8.0, 100.0))
def test_host_concentrations_agree_with_the_graph_within_rounding(k, capsys):
    y = y_grid()
    worst = worst_ulps(host_concentrations(trial, y, k), trial.beta_concentrations(y, k))
    with capsys.disabled():
        print(f"\n[host-graph] k={k}: worst {worst:.2f} ulp over {y.numel()} FP32 values, allowed {HOST_GRAPH_ULPS}")
    assert worst <= HOST_GRAPH_ULPS


def test_sampler_logits_at_both_fp32_extremes():
    tensor = lambda *values: torch.tensor(values, dtype=torch.float32, device=DEVICE)
    # Very negative y: s underflows to zero, the logit is -inf rather than NaN, and the kernel gives exactly alpha = 1.
    low = trial.sampler_logits(tensor(-1e38, -1e4, -200.0), K)
    assert torch.equal(low, tensor(-math.inf, -math.inf, -math.inf))
    # log(expm1(s)) would be inf from s ~ 89; this form is s to rounding, all the way up.
    y = tensor(25.0, 100.0, 1e3, 1e6, 1e30)
    assert torch.equal(trial.sampler_logits(y, K), K * y)
    # The first y at which k softplus(y) overflows FP32, which is k times sooner than softplus alone: finite below, inf at.
    assert torch.isinf(trial.sampler_logits(tensor(1e38), K)).item() and torch.isfinite(trial.sampler_logits(tensor(8e37), K)).item()


def test_log_of_expm1_form_is_caught():
    naive = load_mutant("return s + torch.log(-torch.expm1(-s))", "return torch.log(torch.expm1(s))")
    assert not host_graph_agree(naive, K)
    assert host_graph_agree(trial, K)


def test_sampler_mutations_are_caught():
    for old, new in (("s = k * F.softplus(y)\n", "s = F.softplus(y)\n"), ("return s + torch.log(-torch.expm1(-s))", "return s")):
        assert not host_graph_agree(load_mutant(old, new), K), new


@pytest.mark.parametrize("dtype", (torch.float32, torch.float64), ids=("fp32", "fp64"))
def test_k_one_reproduces_v2_cotangent_logits_and_concentrations_exactly(dtype):
    torch.manual_seed(21)
    grid = torch.tensor([-200.0, -50.0, -5.0, -1.0, 0.0, 1.0, 5.0, 21.0, 100.0, 1e4], device=DEVICE, dtype=dtype)
    y = torch.cat((grid[torch.randint(10, (512, 2 * A), device=DEVICE)], 3.0 * torch.randn(512, 2 * A, device=DEVICE, dtype=dtype)))
    native = natives(1024, dtype)
    native[:8] = 1e-6
    native[8:16] = 1.0 - 1e-6
    for tau, sign in ((0.0, 0.0), (0.01, 1.0), (0.01, -1.0)):
        sign = torch.tensor(sign, device=DEVICE, dtype=dtype)
        assert torch.equal(trial.actor_cotangent(y, native, tau, sign, 1.0), frozen_v2.actor_cotangent(y, native, tau, sign))
    assert torch.equal(trial.sampler_logits(y, 1.0), y)
    for ours, theirs in zip(trial.beta_concentrations(y, 1.0), frozen_v2.beta_concentrations(y)):
        assert torch.equal(ours, theirs)


@pytest.mark.parametrize("mode", ("eager", "captured"))
def test_k_one_reproduces_v2_whole_steps_bitwise(mode):
    """Logits, ring rows and every state tensor, over 30 steps spanning a truncation and a termination."""
    results = []
    for module, extra in ((frozen_v2, {}), (trial, dict(concentration_k=1.0))):
        agent, _ = built(dtype=torch.float32, module=module)
        learner = module.StreamLearner(agent, module.Args(compile=False, **extra))
        runner = module.StepRunner(learner, mode, 64)
        transitions = fixed_transitions(30, torch.float32)
        torch.manual_seed(77)
        logits = [runner.begin(observations(1, torch.float32).cpu().numpy()).copy()]
        for item in transitions:
            staged(runner, item)
            logits.append(runner.step().copy())
        results.append((np.concatenate(logits), runner.ring.clone(), [t.clone() for t in learner.state_tensors()]))
    (logits_v2, ring_v2, state_v2), (logits_v3, ring_v3, state_v3) = results
    assert np.array_equal(logits_v2, logits_v3)
    assert torch.equal(ring_v2, ring_v3)
    for left, right in zip(state_v2, state_v3, strict=True):
        assert torch.equal(left, right)


def cotangent_gap(module, k, dtype=torch.float64):
    """Largest |hand - autograd| beyond tolerance on log pi + tau sign H, over all pairs from a grid including saturated y."""
    grid = torch.tensor([-50.0, -20.0, -5.0, -1.0, -0.1, 0.0, 0.1, 1.0, 5.0, 19.0, 21.0, 100.0, 1e3, 1e5], device=DEVICE, dtype=dtype)
    first, second = torch.meshgrid(grid, grid, indexing="ij")
    y = torch.stack((first.flatten(), second.flatten()), dim=-1).requires_grad_(True)
    worst = 0.0
    for native_value in (1e-6, 0.03, 0.4, 0.5, 0.97, 1.0 - 1e-6):
        native = torch.full((y.shape[0], 1), native_value, device=DEVICE, dtype=dtype)
        for tau, sign in ((0.0, 0.0), (0.01, 1.0), (0.01, -1.0)):
            alpha, beta = reference_concentrations(y, k)
            dist = Beta(alpha, beta, validate_args=False)
            auto, = torch.autograd.grad((dist.log_prob(native) + tau * sign * dist.entropy()).sum(), y)
            hand = module.actor_cotangent(y.detach(), native, tau, torch.tensor(sign, device=DEVICE, dtype=dtype), k)
            assert torch.isfinite(auto).all() and torch.isfinite(hand).all()
            allowed = 1e-8 * (1.0 + auto.abs())  # The hand series truncate near 3e-11 at alpha = 1; scores reach 1e2 here.
            worst = max(worst, ((hand - auto).abs() / allowed).max().item())
    return worst


@pytest.mark.parametrize("k", (K, 0.5, 2.5))
def test_cotangent_matches_autograd_across_y_including_saturated(k):
    assert cotangent_gap(trial, k) <= 1.0


@pytest.mark.parametrize("old,new", (
    ("sigma_a, sigma_b = (k * torch.sigmoid(y)).chunk(2, dim=-1)", "sigma_a, sigma_b = torch.sigmoid(y).chunk(2, dim=-1)"),
    ("alpha, beta = (k * F.softplus(y) + 1.0).chunk(2, dim=-1)", "alpha, beta = (F.softplus(y) + 1.0).chunk(2, dim=-1)"),
    ("d_entropy_a = excess - (alpha - 1.0) * trigamma_shifted(alpha)", "d_entropy_a = excess - (alpha - 1.0) / k * trigamma_shifted(alpha)"),
    ("excess = (alpha + beta - 2.0) * trigamma_sum", "excess = (alpha + beta - 2.0) / k * trigamma_sum"),
), ids=("chain_rule_omits_k", "concentration_omits_k", "entropy_alpha_term_omits_k", "entropy_sum_term_omits_k"))
def test_omitting_k_from_the_cotangent_is_detected(old, new):
    assert cotangent_gap(load_mutant(old, new), K) > 1.0


def test_cotangent_stays_finite_in_fp32_at_saturated_y():
    y = torch.tensor([-1e30, -200.0, -50.0, 0.0, 50.0, 1e4, 1e10, 1e30], dtype=torch.float32, device=DEVICE)
    y = torch.stack(torch.meshgrid(y, y, indexing="ij"), dim=-1).reshape(-1, 2)
    native = torch.full((y.shape[0], 1), 0.3, dtype=torch.float32, device=DEVICE)
    cotangent = trial.actor_cotangent(y, native, 0.01, torch.tensor(1.0, device=DEVICE), K)
    assert torch.isfinite(cotangent).all()


def test_frozen_evaluation_formula_is_the_on_policy_head():
    """benchmarks/sepclip_stream_intentional_v2/frozen_tail.py's act: 1 + k (alpha_k=1 - 1) is what v3 trains, so the measured k=4 is this k."""
    y = 4.0 * torch.randn(4096, 2 * A, device=DEVICE, dtype=torch.float64)
    frozen = [1.0 + K * (part - 1.0) for part in (F.softplus(y) + 1.0).chunk(2, dim=-1)]
    for ours, theirs in zip(trial.beta_concentrations(y, K), frozen):
        assert_close(ours, theirs, 1e-13)
    assert_close(torch.stack(trial.beta_concentrations(torch.zeros(1, 2, device=DEVICE, dtype=torch.float64), K)).flatten(),
                 torch.full((2,), 1.0 + K * math.log(2.0), device=DEVICE, dtype=torch.float64), 1e-14)


def test_tapes_and_rows_hold_raw_y_and_only_the_returned_logits_are_transformed():
    agent, learner, (item, *_) = advanced_learner(dtype=torch.float32)
    logits, row = step_with(learner, item)
    y = learner.tapes["actor"]["y"]
    with torch.no_grad():
        assert torch.equal(y, agent.actor.tape(learner.tapes["actor"]["first_in"])["y"])
    assert torch.equal(row[len(trial.RING_COLUMNS):], y.flatten())
    assert torch.equal(logits, trial.sampler_logits(y, K)) and not torch.equal(logits, y)
    assert torch.equal(learner.begin(learner.tapes["critic"]["first_in"].clone()), trial.sampler_logits(learner.tapes["actor"]["y"], K))


@pytest.mark.parametrize("old,new", (
    ('torch.cat((torch.stack(row), y.flatten()))', 'torch.cat((torch.stack(row), sampler_logits(y, self.k).flatten()))'),
    ('return sampler_logits(y, self.k), torch.cat(', 'return y, torch.cat('),
    ('return sampler_logits(self.tapes["actor"]["y"], self.k)', 'return self.tapes["actor"]["y"]'),
), ids=("row_holds_logits", "step_returns_raw_y", "begin_returns_raw_y"))
def test_swapping_raw_and_transformed_is_caught(old, new):
    module = load_mutant(old, new)
    agent, _ = built(dtype=torch.float32, module=module)
    learner = module.StreamLearner(agent, module.Args(compile=False))
    torch.manual_seed(77)
    first = learner.begin(observations(1, torch.float32))
    begin_ok = torch.equal(first, trial.sampler_logits(learner.tapes["actor"]["y"], K))
    logits, row = step_with(learner, fixed_transitions(1, torch.float32)[0])
    y = learner.tapes["actor"]["y"]
    assert not (begin_ok and torch.equal(logits, trial.sampler_logits(y, K)) and torch.equal(row[len(trial.RING_COLUMNS):], y.flatten()))


@pytest.mark.parametrize("k", (K, 2.5))
def test_captured_step_hands_the_kernel_the_graphs_concentrations(k):
    """The production pairing: logits from the captured graph, read through the fused kernel, against the tape's y at this k."""
    agent, _ = built(dtype=torch.float32)
    learner = trial.StreamLearner(agent, trial.Args(compile=False, concentration_k=k))
    runner = trial.StepRunner(learner, "captured", 64)
    assert runner._graph is not None
    sampler = trial.make_beta_sampler(1, A, -np.ones(A, dtype=np.float32), np.ones(A, dtype=np.float32))
    assert sampler.fused
    torch.manual_seed(77)
    logits = runner.begin(observations(1, torch.float32).cpu().numpy())
    assert worst_ulps(sampler._graph.concentration(logits), reference_concentrations(learner.tapes["actor"]["y"], k)) <= HOST_GRAPH_ULPS
    for index, item in enumerate(fixed_transitions(30, torch.float32)):
        staged(runner, item)
        logits = runner.step()
        y = learner.tapes["actor"]["y"]
        assert worst_ulps(sampler._graph.concentration(logits), reference_concentrations(y, k)) <= HOST_GRAPH_ULPS
        assert torch.equal(runner.ring[index, len(trial.RING_COLUMNS):], y.flatten())


def test_real_trainer_starts_with_the_head_at_k():
    """y is not near zero at init: retraction makes head rows unit-norm, so y = 8 cos, std ~1. The median alpha is still near y = 0's."""
    args = trial.validate_args(trial.Args(exp_name="init", env_threads=1))
    trainer = trial.Trainer(args, "init")
    trainer.start()
    try:
        assert trainer.sample_actions.fused and trainer.runner._graph is not None
        host = trainer.sample_actions._graph.concentration(trainer.logits)
        assert worst_ulps(host, reference_concentrations(trainer.learner.tapes["actor"]["y"])) <= HOST_GRAPH_ULPS
        with torch.no_grad():
            y = trainer.agent.actor.tape(observations(4096, torch.float32))["y"]
        assert y.abs().max().item() <= 8.0 + 1e-3 and 0.5 < y.std().item() < 2.0
        assert abs(torch.cat(reference_concentrations(y)).median().item() - (1.0 + K * math.log(2.0))) < 0.3
    finally:
        trainer.envs.close()


def test_logged_policy_metrics_and_entropy_read_raw_y_under_k():
    agent, learner, (item, *_) = advanced_learner(dtype=torch.float32)
    rows = []
    for _ in range(8):
        _, row = step_with(learner, item)
        rows.append(row)
    rows = torch.stack(rows)
    named = trial.interval_metrics(agent, learner, rows)
    alpha, beta = reference_concentrations(rows[:, len(trial.RING_COLUMNS):])
    for name, values in (("alpha", alpha), ("beta", beta)):
        for suffix, q in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
            assert torch.equal(named[f"policy/{name}_{suffix}"], values.flatten().quantile(q))
    expected = (Beta(alpha, beta, validate_args=False).entropy() + agent.log_action_scale).sum(-1).mean()
    assert torch.equal(named["losses/entropy"], expected)
    k_one = (Beta(*reference_concentrations(rows[:, len(trial.RING_COLUMNS):], 1.0), validate_args=False).entropy()
             + agent.log_action_scale).sum(-1).mean()
    assert (expected - k_one).abs().item() > 0.1, "k must visibly move the logged entropy"


def test_diagnostic_log_prob_uses_k():
    y, native = 2.0 * torch.randn(16, 2 * A, device=DEVICE, dtype=torch.float32), natives(16, torch.float32)
    expected = Beta(*reference_concentrations(y.double()), validate_args=False).log_prob(native.double()).sum(-1)
    assert torch.equal(trial.beta_log_prob(y, native, K), expected)
    assert not torch.equal(trial.beta_log_prob(y, native, 1.0), expected)


# --- Per-head lambdas: v4's own change. ---------------------------------------------------------------------------------
@pytest.mark.parametrize("mode,dtype", (("eager", torch.float64), ("eager", torch.float32), ("captured", torch.float64),
                                        ("captured", torch.float32)), ids=("eager_fp64", "eager_fp32", "captured_fp64", "captured_fp32"))
def test_default_lambdas_reproduce_v3_whole_steps_bitwise(mode, dtype):
    """Logits, ring rows, every state tensor and the diagnostics rows, over 60 steps spanning a truncation and a termination."""
    results = []
    for module in (frozen_v3, trial):
        agent, _ = built(dtype=dtype, module=module)
        learner = module.StreamLearner(agent, module.Args(compile=False))
        runner = module.StepRunner(learner, mode, 64)
        diagnostics = module.BoundDiagnostics(learner)
        transitions = fixed_transitions(60, dtype)
        torch.manual_seed(77)
        logits = [runner.begin(observations(1, dtype).cpu().numpy()).copy()]
        for item in transitions:
            staged(runner, item)
            diagnostics.measure(item.x_transition, item.native, item.reward, item.terminated, bool(item.done.item()))
            logits.append(runner.step().copy())
        assert diagnostics.history.maxlen == 31
        assert len(diagnostics.rows) == 60
        results.append((np.concatenate(logits), runner.ring.clone(), [t.clone() for t in learner.state_tensors()],
                        diagnostics.rows))
    (logits_v3, ring_v3, state_v3, rows_v3), (logits_v4, ring_v4, state_v4, rows_v4) = results
    assert np.array_equal(logits_v3, logits_v4)
    assert torch.equal(ring_v3, ring_v4)
    for left, right in zip(state_v3, state_v4, strict=True):
        assert torch.equal(left, right)
    for row_v3, row_v4 in zip(rows_v3, rows_v4, strict=True):
        assert sorted(row_v3) == sorted(row_v4)
        for name, value in row_v3.items():
            assert torch.equal(value, row_v4[name]), name


@pytest.mark.parametrize("compile_flag", (False, True), ids=("eager", "captured"))
def test_default_lambdas_reproduce_v3_main_bitwise(compile_flag, tmp_path, monkeypatch):
    """The whole main on a scripted env: every action, every staged field and the saved optimizer state."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    env_a, staged_a, run_a = run_scripted(frozen_v3, monkeypatch, tmp_path / "a", compile_flag, steps=12)
    env_b, staged_b, run_b = run_scripted(trial, monkeypatch, tmp_path / "b", compile_flag, steps=12)
    assert len(env_a.actions) == len(env_b.actions) == 12
    for left, right in zip(env_a.actions, env_b.actions, strict=True):
        assert np.array_equal(left, right)
    for row_a, row_b in zip(staged_a, staged_b, strict=True):
        for left, right in zip(row_a, row_b, strict=True):
            assert np.array_equal(left, right)
    saved_a = torch.load(run_a / "final_state.pt", weights_only=False)
    saved_b = torch.load(run_b / "final_state.pt", weights_only=False)
    for label in trial.LABELS:
        for name, value in saved_a["optimizer"][label].items():
            assert torch.equal(value, saved_b["optimizer"][label][name]), (label, name)
        for name, value in saved_a[label].items():
            assert torch.equal(value, saved_b[label][name]), (label, name)
    assert (saved_b["args"]["trace_lambda_actor"], saved_b["args"]["trace_lambda_critic"]) == (0.8, 0.8)


def test_split_lambdas_give_each_head_its_own_trace_recursion_and_sigma_rate():
    """At (0.95, 0.8): trace = gamma lambda_label e + g, and sigma += (1 - gamma lambda_label)(A - sigma), per head, by hand."""
    agent, args = built(**SPLIT)
    learner = trial.StreamLearner(agent, args)
    decays = {"actor": 0.99 * 0.95, "critic": 0.99 * 0.8}
    for label in trial.LABELS:
        assert learner.heads[label].decay == learner.decays[label] == decays[label]
    learner.begin(observations(1))
    transitions = fixed_transitions(9)
    for item in transitions[:8]:
        step_with(learner, item)
    before = {label: (learner.heads[label].trace.clone(), learner.heads[label].sigma.clone()) for label in trial.LABELS}
    seen = {}

    def observer(delta, plans):
        seen["plans"] = plans
        gradients = learner.gradients(delta, transitions[8].native)
        seen["gradients"] = {label: learner.heads[label].flatten(gradients[label]) for label in trial.LABELS}

    step_with(learner, transitions[8], observer=observer)
    for label in trial.LABELS:
        decay, (trace, sigma) = decays[label], before[label]
        plan, gradient = seen["plans"][label], seen["gradients"][label]
        assert torch.count_nonzero(trace).item() > 0
        assert_close(plan["trace"], decay * trace + gradient, 1e-12)
        expected_sigma = sigma + (1.0 - decay) * (plan["grad_energy"] - sigma)
        assert_close(plan["sigma"], expected_sigma, 1e-13)
        assert_close(learner.heads[label].sigma, expected_sigma, 1e-13)
        assert_close(plan["sigma_hat"], expected_sigma / (1.0 - decay ** 9), 1e-12)
        other = decays["critic" if label == "actor" else "actor"]
        assert not torch.allclose(plan["trace"], other * trace + gradient, rtol=1e-6, atol=0.0), "the other head's decay fits too"


def test_split_lambdas_change_only_the_heads_they_name():
    """Raising only the actor's lambda leaves the critic's first update bitwise; the actor's differs."""
    plans = []
    for lambdas in (None, SPLIT):
        agent, learner, (item, *_) = advanced_learner(steps=0, **(lambdas or {}))
        seen = {}
        step_with(learner, item, observer=lambda delta, p: seen.update(p))
        step_with(learner, item, observer=lambda delta, p: seen.update(p))  # Second step: the trace now carries decay.
        plans.append(seen)
    for name in ("trace", "sigma", "sigma_hat", "step"):
        assert torch.equal(plans[0]["critic"][name], plans[1]["critic"][name]), name
        assert not torch.equal(plans[0]["actor"][name], plans[1]["actor"][name]), name


def history_states(decay, floor=6e-4):
    """Independently: the fewest terms n with decay^n at or below the floor; the deque holds the n - 1 past ones."""
    n = 1
    while decay ** n > floor:
        n += 1
    return n


@pytest.mark.parametrize("lambdas,expected", ((None, 31), (SPLIT, 120), (dict(trace_lambda_actor=0.8, trace_lambda_critic=0.95), 120),
                                              (dict(trace_lambda_actor=0.5, trace_lambda_critic=0.3), 10),
                                              (dict(trace_lambda_actor=0.99, trace_lambda_critic=0.99), 369)),
                         ids=("default", "actor_095", "critic_095", "short", "long"))
def test_diagnostics_history_follows_the_longest_decay(lambdas, expected):
    agent, args = built(**(lambdas or {}))
    learner = trial.StreamLearner(agent, args)
    diagnostics = trial.BoundDiagnostics(learner)
    longest = max(0.99 * value for value in lambdas_of(lambdas))
    assert diagnostics.history.maxlen == history_states(longest) - 1 == expected
    if lambdas is None:
        assert diagnostics.history.maxlen == frozen_v3.HISTORY - 1


def test_diagnostics_history_fills_to_its_length_and_drops_the_oldest():
    agent, learner, _ = advanced_learner(steps=0, **SPLIT)
    diagnostics = trial.BoundDiagnostics(learner)
    item = fixed_transitions(1)[0]
    item = SimpleNamespace(**{**vars(item), "done": torch.zeros_like(item.done), "terminated": torch.zeros_like(item.done)})
    firsts = []
    for _ in range(diagnostics.history.maxlen + 5):
        firsts.append(learner.tapes["critic"]["first_in"].clone())
        diagnostics.measure(item.x_transition, item.native, item.reward, item.terminated, False)
        step_with(learner, item)
    assert len(diagnostics.history) == 120
    assert torch.equal(diagnostics.history[0][0], firsts[5]) and torch.equal(diagnostics.history[-1][0], firsts[-1])
