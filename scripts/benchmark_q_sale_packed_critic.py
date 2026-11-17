"""Exact packed-twin critic candidate and checkpoint microbenchmark; run via mlq.

No training-policy change. Eight original Linear constructors consume RNG in
the original order, then four pairs of weights/biases become batched GEMMs.
Parity is required before timing: FP32/FP64 outputs, raw and SALE derivatives,
parameter gradients, state conversion, and fused Adam with real saved moments.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime

BASE_MODULE = "cleanrl.ppo_continuous_action_q_sale_pathwise_fisher_v18"
BASE_SHA256 = "1a034dc7e51bed687e8e7c39d1f2f893d1ae3f4356f59eac4ceaf19b9a424a99"
PAIRS = (("q01", "q02"), ("q1", "q4"), ("q2", "q5"), ("q3", "q6"))
REFERENCE_ORDER = ("q01", "q1", "q2", "q3", "q02", "q4", "q5", "q6")


@dataclass(frozen=True)
class LinearReadout:
    """Unregistered views for read-only legacy audits; optimize packed leaves."""
    weight: torch.Tensor
    bias: torch.Tensor

    def __call__(self, inputs):
        return F.linear(inputs, self.weight, self.bias)


class PackedTwinCritic(nn.Module):
    """Identical twin networks in four head-batched matrix multiplications."""
    def __init__(self, state_dim, action_dim, zs_dim=256, hdim=256):
        super().__init__()
        dims = ((state_dim+action_dim, hdim), (2*zs_dim+hdim, hdim), (hdim, hdim), (hdim, 1))
        # Do not initialize an ensemble tensor directly: its fan-in and RNG
        # order would silently alter the critic and all later encoder weights.
        originals = [nn.Linear(inputs, outputs) for inputs, outputs in (*dims, *dims)]
        for i in range(4):
            self.register_parameter(f"weight{i}", nn.Parameter(torch.stack((originals[i].weight.detach(), originals[i+4].weight.detach()))))
            self.register_parameter(f"bias{i}", nn.Parameter(torch.stack((originals[i].bias.detach(), originals[i+4].bias.detach()))))

    @staticmethod
    def _linear(inputs, weight, bias):
        return torch.bmm(inputs, weight.transpose(1, 2))+bias[:, None, :]

    def features(self, state, action, zsa, zs):
        sa = torch.cat((state, action), -1).unsqueeze(0).expand(2, -1, -1)
        first = self._linear(sa, self.weight0, self.bias0)
        first = first/first.abs().mean(-1, keepdim=True).clamp_min(1e-8)
        embeddings = torch.cat((zsa, zs), -1).unsqueeze(0).expand(2, -1, -1)
        first = torch.cat((first, embeddings), -1)
        first = F.elu(self._linear(first, self.weight1, self.bias1))
        return F.elu(self._linear(first, self.weight2, self.bias2))

    @property
    def head_weight(self):
        return self.weight3[:, 0, :]

    @property
    def head_bias(self):
        return self.bias3[:, 0]

    def forward(self, state, action, zsa, zs):
        output = self._linear(self.features(state, action, zsa, zs), self.weight3, self.bias3)
        return output.squeeze(-1).transpose(0, 1)

    def legacy_linear(self, name):
        for layer, names in enumerate(PAIRS):
            if name in names:
                head = names.index(name)
                return LinearReadout(getattr(self, f"weight{layer}")[head], getattr(self, f"bias{layer}")[head])
        raise AttributeError(name)

    @property
    def q01(self): return self.legacy_linear("q01")
    @property
    def q02(self): return self.legacy_linear("q02")
    @property
    def q1(self): return self.legacy_linear("q1")
    @property
    def q4(self): return self.legacy_linear("q4")
    @property
    def q2(self): return self.legacy_linear("q2")
    @property
    def q5(self): return self.legacy_linear("q5")
    @property
    def q3(self): return self.legacy_linear("q3")
    @property
    def q6(self): return self.legacy_linear("q6")


def pack_critic_state(reference_state):
    return {f"{kind}{layer}": torch.stack([reference_state[f"{name}.{kind}"].detach() for name in names]).clone()
            for layer, names in enumerate(PAIRS) for kind in ("weight", "bias")}


def unpack_critic_state(packed_state):
    lookup = {name: (layer, head) for layer, names in enumerate(PAIRS) for head, name in enumerate(names)}
    return {f"{name}.{kind}": packed_state[f"{kind}{lookup[name][0]}"][lookup[name][1]].detach().clone()
            for name in REFERENCE_ORDER for kind in ("weight", "bias")}


def copy_reference_adam_to_packed(reference_optimizer, reference, packed_optimizer, packed):
    """Copy actual Adam moments, requiring equal scalar clocks for both heads."""
    if len(reference_optimizer.param_groups) != 1 or len(packed_optimizer.param_groups) != 1:
        raise ValueError("conversion requires the original one-group critic Adam")
    reference_parameters = dict(reference.named_parameters())
    packed_optimizer.state.clear()
    for layer, names in enumerate(PAIRS):
        for kind in ("weight", "bias"):
            sources = [reference_optimizer.state.get(reference_parameters[f"{name}.{kind}"], {}) for name in names]
            if set(sources[0]) != set(sources[1]):
                raise ValueError("twin Adam state fields differ")
            target = getattr(packed, f"{kind}{layer}")
            if not sources[0]:
                continue
            state = {}
            for key in sources[0]:
                left, right = sources[0][key], sources[1][key]
                if key == "step":
                    torch.testing.assert_close(left, right, rtol=0, atol=0)
                    state[key] = left.detach().clone()
                elif isinstance(left, torch.Tensor) and left.shape == reference_parameters[f"{names[0]}.{kind}"].shape:
                    state[key] = torch.stack((left, right)).detach().clone()
                else:
                    raise ValueError(f"unsupported Adam state field: {key}")
            packed_optimizer.state[target] = state


def copy_packed_adam_to_reference(packed_optimizer, packed, reference_optimizer, reference):
    parameters = dict(reference.named_parameters())
    reference_optimizer.state.clear()
    for layer, names in enumerate(PAIRS):
        for kind in ("weight", "bias"):
            source = packed_optimizer.state.get(getattr(packed, f"{kind}{layer}"), {})
            for head, name in enumerate(names):
                reference_optimizer.state[parameters[f"{name}.{kind}"]] = {
                    key: (value if key == "step" else value[head]).detach().clone() for key, value in source.items()}


def make_adam(critic, saved_state=None):
    optimizer = torch.optim.Adam(critic.parameters(), lr=3e-4, eps=1e-8, fused=True)
    if saved_state is not None:
        optimizer.load_state_dict(copy.deepcopy(saved_state))
    return optimizer


def matching_packed_adam(reference_optimizer, reference, packed):
    # Preserve every option, including loaded nondefault betas/eps/LR/Adam mode.
    options = {key: value.detach().clone() if isinstance(value, torch.Tensor) else copy.deepcopy(value)
               for key, value in reference_optimizer.param_groups[0].items() if key != "params"}
    optimizer = torch.optim.Adam(packed.parameters(), **options)
    copy_reference_adam_to_packed(reference_optimizer, reference, optimizer, packed)
    return optimizer


def prefixed(state, prefix):
    return {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}


def relative_error(left, right):
    return float(((left-right).norm()/right.norm().clamp_min(1e-30)).detach().cpu())


def compare(left, right, dtype):
    atol, rtol = (2e-4, 3e-5) if dtype == torch.float32 else (2e-9, 2e-9)
    expected, actual = left.detach(), right.detach()
    finite = torch.isfinite(expected) & torch.isfinite(actual)
    if not bool(finite.all().cpu()):
        return {"passed": False, "nonfinite_elements": int((~finite).sum().cpu()), "atol": atol, "rtol": rtol}
    expected64, actual64 = expected.double().flatten(), actual.double().flatten()
    error = (expected64-actual64).abs()
    tolerance = atol+rtol*actual64.abs()  # Same argument order as the original assert_close.
    violations = error > tolerance
    relative = relative_error(expected64, actual64)
    relative_limit = 5e-4 if dtype == torch.float32 else 2e-8
    left_norm, right_norm = expected64.norm(), actual64.norm()
    cosine = (expected64@actual64)/(left_norm*right_norm).clamp_min(1e-300)
    worst = int(error.argmax().cpu())
    selected = torch.topk(torch.where(violations, error, -torch.ones_like(error)),
                         min(8, int(violations.sum().cpu()))).indices
    details = [{"index": [int(i) for i in np.unravel_index(int(index), tuple(expected.shape))] if expected.ndim else [],
                "reference": float(expected64[index].cpu()), "packed": float(actual64[index].cpu()),
                "absolute_error": float(error[index].cpu()), "allowed_error": float(tolerance[index].cpu())}
               for index in selected.cpu().tolist()]
    quantiles = torch.quantile(error, torch.tensor([.5, .9, .99, 1.], dtype=torch.float64, device=error.device))
    return {"passed": not bool(violations.any().cpu()) and relative <= relative_limit,
            "relative_l2_error": relative, "relative_l2_limit": relative_limit,
            "reference_l2_norm": float(left_norm.cpu()), "packed_l2_norm": float(right_norm.cpu()),
            "reference_rms": float(expected64.square().mean().sqrt().cpu()),
            "gradient_or_output_cosine": float(cosine.cpu()) if float((left_norm*right_norm).cpu()) > 0 else None,
            "maximum_absolute_error": float(error.max().cpu()), "atol": atol, "rtol": rtol,
            "element_count": expected.numel(), "elementwise_tolerance_violations": int(violations.sum().cpu()),
            "absolute_error_quantiles_50_90_99_100": quantiles.cpu().tolist(),
            "maximum_error_reference_value": float(expected64[worst].cpu()),
            "maximum_error_packed_value": float(actual64[worst].cpu()), "worst_violations": details}


def failed_checks(report, prefix=""):
    result = []
    if isinstance(report, dict):
        if report.get("passed") is False:
            result.append(prefix or "root")
        for key, value in report.items():
            result.extend(failed_checks(value, f"{prefix}.{key}" if prefix else key))
    elif isinstance(report, list):
        for i, value in enumerate(report):
            result.extend(failed_checks(value, f"{prefix}[{i}]"))
    return result


def models(module, checkpoint, shape, dtype):
    reference = module.Critic(*shape).cuda().to(dtype=dtype)
    packed = PackedTwinCritic(*shape).cuda().to(dtype=dtype)
    reference.load_state_dict(prefixed(checkpoint["agent"], "critic."))
    packed.load_state_dict(pack_critic_state(reference.state_dict()))
    return reference, packed


def objective_fn(critic, module):
    def objective(state, actions, zsa, zs, targets):
        return module.lap_huber((critic(state, actions, zsa, zs)-targets).abs(), 1.)
    return graph_compile(objective)


def construction_contract(module, shape):
    cpu_rng = torch.random.get_rng_state()
    reference = module.Critic(*shape)
    after_reference = torch.random.get_rng_state()
    next_encoder = module.Encoder(shape[0], shape[1], shape[2], shape[3])
    torch.random.set_rng_state(cpu_rng)
    packed = PackedTwinCritic(*shape)
    after_packed = torch.random.get_rng_state()
    next_packed_encoder = module.Encoder(shape[0], shape[1], shape[2], shape[3])
    assert torch.equal(after_reference, after_packed)
    for name, value in reference.state_dict().items():
        torch.testing.assert_close(value, unpack_critic_state(packed.state_dict())[name], rtol=0, atol=0)
    for name, value in next_encoder.state_dict().items():
        torch.testing.assert_close(value, next_packed_encoder.state_dict()[name], rtol=0, atol=0)
    return {"original_constructor_rng_consumption_exact": True, "next_encoder_initialization_exact": True,
            "initial_parameters_exact": True, "cpu_forward_executed": False}


def parity_contract(module, checkpoint, shape, batch, dtype, arrays):
    def save(name, reference, packed):
        arrays[f"{str(dtype).split('.')[-1]}__reference__{name}"] = reference.detach().cpu().numpy().copy()
        arrays[f"{str(dtype).split('.')[-1]}__packed__{name}"] = packed.detach().cpu().numpy().copy()
    reference, packed = models(module, checkpoint, shape, dtype)
    inputs = [x.detach().to(dtype=dtype).clone().requires_grad_(True) for x in batch[:4]]
    packed_inputs = [x.detach().clone().requires_grad_(True) for x in inputs]
    target = batch[4].to(dtype=dtype)
    reference_forward, packed_forward = graph_compile(reference), graph_compile(packed)
    left, right = reference_forward(*inputs), packed_forward(*packed_inputs)
    save("outputs", left, right)
    report = {"outputs": compare(left, right, dtype)}
    left_features = graph_compile(reference.features)(*inputs)
    right_features = graph_compile(packed.features)(*packed_inputs)
    report["features"] = compare(left_features, right_features, dtype)
    save("features", left_features, right_features)
    report["head_weight"] = compare(reference.head_weight, packed.head_weight, dtype)
    report["head_bias"] = compare(reference.head_bias, packed.head_bias, dtype)
    left_loss = module.lap_huber((left-target).abs(), 1.)
    right_loss = module.lap_huber((right-target).abs(), 1.)
    left_grad = torch.autograd.grad(left_loss, (*inputs, *reference.parameters()))
    right_grad = torch.autograd.grad(right_loss, (*packed_inputs, *packed.parameters()))
    for name, expected, actual in zip(("state_gradient", "action_direct_gradient", "zsa_gradient", "zs_gradient"), left_grad[:4], right_grad[:4]):
        report[name] = compare(expected, actual, dtype)
        save(name, expected, actual)
    unpacked_gradients = unpack_critic_state(dict(zip(dict(packed.named_parameters()), right_grad[4:])))
    report["parameter_gradient"] = {name: compare(expected, unpacked_gradients[name], dtype)
                                     for name, expected in zip(dict(reference.named_parameters()), left_grad[4:])}
    for name, expected in zip(dict(reference.named_parameters()), left_grad[4:]):
        save(f"parameter_gradient__{name}", expected, unpacked_gradients[name])
    # Actor-relevant total action/state gradients through the frozen SALE model.
    encoder = module.Encoder(shape[0], shape[1], shape[2], shape[3]).cuda().to(dtype=dtype)
    encoder.load_state_dict(prefixed(checkpoint["agent"], "fixed_encoder."))
    encoder.requires_grad_(False)
    def integrated(critic):
        def function(state, action):
            zs = encoder.zs(state)
            return critic(state, action, encoder.zsa(zs, action), zs).mean()
        return graph_compile(function)
    states, actions = inputs[:2]
    integrated_left = integrated(reference)(states, actions)
    integrated_right = integrated(packed)(packed_inputs[0], packed_inputs[1])
    for name, expected, actual in zip(("state_total_sale_gradient", "action_total_sale_gradient"),
                                     torch.autograd.grad(integrated_left, (states, actions)),
                                     torch.autograd.grad(integrated_right, tuple(packed_inputs[:2]))):
        report[name] = compare(expected, actual, dtype)
        save(name, expected, actual)
    reference_optimizer = make_adam(reference, checkpoint["optimizers"]["critic"])
    packed_optimizer = matching_packed_adam(reference_optimizer, reference, packed)
    reference_loss, packed_loss = objective_fn(reference, module), objective_fn(packed, module)
    fixed = [x.detach() for x in inputs]
    steps = []
    for _ in range(3):
        before_reference = {name: value.detach().clone() for name, value in reference.state_dict().items()}
        before_packed = unpack_critic_state(packed.state_dict())
        reference_optimizer.zero_grad(set_to_none=True)
        packed_optimizer.zero_grad(set_to_none=True)
        reference_loss(*fixed, target).backward()
        packed_loss(*fixed, target).backward()
        reference_optimizer.step()
        packed_optimizer.step()
        unpacked = unpack_critic_state(packed.state_dict())
        errors = {name: compare(value, unpacked[name], dtype) for name, value in reference.state_dict().items()}
        reference_delta = torch.cat([(value-before_reference[name]).flatten() for name, value in reference.state_dict().items()])
        packed_delta = torch.cat([(unpacked[name]-before_packed[name]).flatten() for name in reference.state_dict()])
        delta_relative = relative_error(reference_delta, packed_delta)
        delta_limit = 3e-3 if dtype == torch.float32 else 3e-7
        delta_atol = 5e-7 if dtype == torch.float32 else 1e-11
        delta_rtol = 3e-3 if dtype == torch.float32 else 3e-7
        delta_violations = (reference_delta-packed_delta).abs() > delta_atol+delta_rtol*packed_delta.abs()
        # Both heads retain exactly the same update clock after packing.
        roundtrip = make_adam(reference)
        copy_packed_adam_to_reference(packed_optimizer, packed, roundtrip, reference)
        state_errors = {}
        for name, parameter in reference.named_parameters():
            for key, value in reference_optimizer.state[parameter].items():
                state_errors[f"{name}.{key}"] = compare(value, roundtrip.state[parameter][key], dtype)
        steps.append({"parameters": errors, "optimizer_states": state_errors,
                      "actual_update_delta": {
                          "passed": delta_relative <= delta_limit and not bool(delta_violations.any().cpu()),
                          "relative_l2_error": delta_relative, "relative_l2_limit": delta_limit,
                          "atol": delta_atol, "rtol": delta_rtol,
                          "elementwise_tolerance_violations": int(delta_violations.sum().cpu()),
                          "maximum_absolute_error": float((reference_delta-packed_delta).abs().max().cpu())}})
    report["three_adam_step_parity"] = steps
    report["saved_adam_moments_converted_and_checked"] = True
    report["failed_checks"] = failed_checks(report)
    report["passed"] = not report["failed_checks"]
    return report


def float64_diagnostics(arrays):
    result = {}
    for key in arrays:
        prefix = "float64__reference__"
        if not key.startswith(prefix):
            continue
        name = key[len(prefix):]
        truth = arrays[key].astype(np.float64)
        row = {}
        for model in ("reference", "packed"):
            single_key = f"float32__{model}__{name}"
            if single_key not in arrays:
                continue
            value = arrays[single_key].astype(np.float64)
            nonfinite_truth = int((~np.isfinite(truth)).sum())
            nonfinite_value = int((~np.isfinite(value)).sum())
            if nonfinite_truth or nonfinite_value:
                row[model] = {"finite_inputs": False, "nonfinite_float64_reference_elements": nonfinite_truth,
                              "nonfinite_float32_elements": nonfinite_value,
                              "relative_l2_error_vs_float64_reference": None,
                              "maximum_absolute_error_vs_float64_reference": None}
                continue
            error = value-truth
            row[model] = {"finite_inputs": True,
                          "relative_l2_error_vs_float64_reference": float(np.linalg.norm(error)/max(np.linalg.norm(truth), 1e-300)),
                          "maximum_absolute_error_vs_float64_reference": float(np.max(np.abs(error)))}
        result[name] = row
    return result


class Arm:
    def __init__(self, critic, optimizer, module, batch, case):
        self.critic, self.optimizer = critic, optimizer
        self.output = torch.zeros((), device="cuda") if case == "backward_adam" else torch.zeros(len(batch[0]), 2, device="cuda")
        function = objective_fn(critic, module) if case == "backward_adam" else graph_compile(critic)
        def step():
            if case == "backward_adam":
                optimizer.zero_grad(set_to_none=False)
                loss = function(*batch)
                loss.backward()
                optimizer.step()
                self.output.copy_(loss.detach())
            else:
                with torch.no_grad():
                    self.output.copy_(function(*batch[:4]))
        self.graph = capture_steps([step], optimizers=[optimizer] if case == "backward_adam" else [],
                                   state_tensors=[self.output])[0]
        self.snapshot = [(p, p.detach().clone()) for p in critic.parameters()]
        self.snapshot += [(v, v.detach().clone()) for s in optimizer.state.values() for v in s.values() if isinstance(v, torch.Tensor)]

    @torch.no_grad()
    def restore(self):
        for destination, source in self.snapshot:
            destination.copy_(source)

    def measure(self, count):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        wall = time.perf_counter()
        start.record()
        for _ in range(count):
            self.graph.replay()
        end.record()
        end.synchronize()
        return {"gpu_stream_ms_per_step": start.elapsed_time(end)/count,
                "synchronized_wall_ms_per_step": 1000*(time.perf_counter()-wall)/count}


def profile_arm(arm, destination):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profiler:
        for _ in range(8):
            arm.graph.replay()
        torch.cuda.synchronize()
    profiler.export_chrome_trace(str(destination))
    events = [e for e in profiler.events() if str(e.device_type).endswith("CUDA")]
    kernels = {}
    for event in events:
        row = kernels.setdefault(event.name, {"count": 0, "total_device_us": 0.})
        row["count"] += 1
        row["total_device_us"] += event.device_time_total
    return {"trace": str(destination), "replays": 8, "cuda_event_count": len(events),
            "kernels": sorted((dict(name=name, **row) for name, row in kernels.items()), key=lambda row: row["total_device_us"], reverse=True)}


def benchmark(module, checkpoint, shape, batch, cli, case):
    reference, packed = models(module, checkpoint, shape, torch.float32)
    reference_optimizer = make_adam(reference, checkpoint["optimizers"]["critic"])
    packed_optimizer = matching_packed_adam(reference_optimizer, reference, packed)
    arms = {"reference": Arm(reference, reference_optimizer, module, batch, case),
            "packed": Arm(packed, packed_optimizer, module, batch, case)}
    for arm in arms.values():
        arm.measure(32)
    trials = []
    for i in range(cli.repeats):
        for arm in arms.values():
            arm.restore()
        sequence = ("reference", "packed", "packed", "reference") if i % 2 == 0 else ("packed", "reference", "reference", "packed")
        measurements = [(name, arms[name].measure(cli.steps)) for name in sequence]
        means = {name: {key: float(np.mean([row[key] for arm, row in measurements if arm == name]))
                       for key in measurements[0][1]} for name in arms}
        trials.append({"order": sequence, "measurements": measurements, "means": means,
                       "gpu_speedup": means["reference"]["gpu_stream_ms_per_step"]/means["packed"]["gpu_stream_ms_per_step"],
                       "wall_speedup": means["reference"]["synchronized_wall_ms_per_step"]/means["packed"]["synchronized_wall_ms_per_step"]})
    result = {"case": case, "steps_per_block": cli.steps, "paired_ABBA_trials": trials,
              "median_gpu_speedup": float(np.median([r["gpu_speedup"] for r in trials])),
              "median_wall_speedup": float(np.median([r["wall_speedup"] for r in trials]))}
    if cli.profile:
        result["profiles"] = {}
        for name, arm in arms.items():
            try:
                result["profiles"][name] = profile_arm(arm, cli.output_dir/f"{case}_{name}_trace.json")
            except (RuntimeError, AttributeError) as error:
                result["profiles"][name] = {"unavailable": str(error)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT/"runs/HalfCheetah-v4__q_sale_v18_fresh_fisher_kl003__1__1794683678/checkpoint_4013696.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"benchmarks/q_sale_v18/packed_critic")
    parser.add_argument("--history-index", type=int, default=-1)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--context-label", default="unspecified; record co-running workload externally")
    parser.add_argument("--contracts-only", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--benchmark-despite-parity-failure", action="store_true",
                        help="diagnostic timing only; preserve failed checks and mark integration ineligible")
    cli = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; no CPU model fallback")
    if cli.steps <= 0 or cli.repeats < 3:
        raise ValueError("positive block steps and at least three paired trials are required")
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    module = importlib.import_module(BASE_MODULE)
    if hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest() != BASE_SHA256:
        raise ValueError("v18 source changed; benchmark requires frozen1a034d implementation")
    checkpoint = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint["implementation_sha256"] != BASE_SHA256:
        raise ValueError("checkpoint and frozen v18 implementation mismatch")
    state = checkpoint["agent"]
    state_dim = state["actor.0.weight"].shape[1]
    action_dim = state["critic.q01.weight"].shape[1]-state_dim
    shape = (state_dim, action_dim, state["encoder.zs3.weight"].shape[0], state["critic.q3.weight"].shape[1])
    history = checkpoint["training_history"]
    observations = history["observations"][cli.history_index].cuda()
    actions = history["actions"][cli.history_index].cuda()
    targets = history["targets"][cli.history_index].cuda()
    if len(observations) != 256:
        raise ValueError("this production microbenchmark requires actual saved256-row critic batches")
    encoder = module.Encoder(*shape).cuda()
    encoder.load_state_dict(prefixed(state, "fixed_encoder."))
    encoder.requires_grad_(False)
    def feature_values(obs, acts):
        zs = encoder.zs(obs)
        return encoder.zsa(zs, acts), zs
    with torch.no_grad():
        zsa, zs = (x.clone() for x in graph_compile(feature_values)(observations, actions))
    batch = (observations, actions, zsa, zs, targets)
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "checkpoint": str(cli.checkpoint.resolve()), "checkpoint_sha256": hashlib.sha256(cli.checkpoint.read_bytes()).hexdigest(),
              "module_sha256": BASE_SHA256, "context_label": cli.context_label,
              "device": torch.cuda.get_device_name(), "torch": str(torch.__version__),
              "precision": {"matmul": torch.get_float32_matmul_precision(), "allow_tf32": torch.backends.cuda.matmul.allow_tf32},
              "batch_size": len(observations), "history_index": cli.history_index,
              "shape": shape, "seed": 1,
              "limits": ["Microbenchmarks isolate critic forward and critic loss/backward/Adam with actual states/features/targets. Encoder updates, next-policy target draws, LAP sampling/history and target refreshes are excluded.",
                         "Frozen SALE features are precomputed in the same coordinates as fitting. Separate parity checks exercise actor-relevant action derivatives through SALE.",
                         "ABBA pairs share one process/device and the recorded co-run context; speedups are not end-to-end training claims."],
              "construction_contract": construction_contract(module, shape), "parity": {},
              "parity_tolerance_policy": "unchanged from original36bb7ea0 prototype; collect every numerical failure before deciding eligibility",
              "integration_eligible": False}
    arrays = {}
    for dtype in (torch.float32, torch.float64):
        try:
            result = parity_contract(module, checkpoint, shape, batch, dtype, arrays)
        except Exception as error:
            result = {"passed": False, "runtime_error": repr(error), "error_type": type(error).__name__}
        report["parity"][str(dtype)] = result
        (cli.output_dir/"packed_critic_contracts.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        np.savez_compressed(cli.output_dir/"packed_critic_parity_arrays.npz", **arrays)
        print(json.dumps({"parity": str(dtype), "passed": result["passed"],
                          "failed_checks": result.get("failed_checks", []), "runtime_error": result.get("runtime_error")}), flush=True)
        if "runtime_error" in result:
            raise SystemExit(2)
    report["float32_against_float64_reference"] = float64_diagnostics(arrays)
    report["integration_eligible"] = all(result["passed"] for result in report["parity"].values())
    (cli.output_dir/"packed_critic_contracts.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    if not report["integration_eligible"] and (cli.contracts_only or not cli.benchmark_despite_parity_failure):
        raise SystemExit(2)
    if not cli.contracts_only:
        report["diagnostic_timing_despite_failed_parity"] = not report["integration_eligible"]
        report["benchmarks"] = [benchmark(module, checkpoint, shape, batch, cli, case) for case in ("forward", "backward_adam")]
        (cli.output_dir/"packed_critic_benchmark.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        print(json.dumps({"integration_eligible": report["integration_eligible"],
                          "results": [{key: r[key] for key in ("case", "median_gpu_speedup", "median_wall_speedup")} for r in report["benchmarks"]]}), flush=True)
        if not report["integration_eligible"]:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
