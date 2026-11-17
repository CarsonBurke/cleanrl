"""Selective TF32x3 GEMM prototype for frozen Fisher-v18; execute via mlq.

Only q1/q2/q4/q5 change their matrix-product implementation. Parameter names,
initialization, FP32 storage/Adam/nonlinearities/losses, actor, and the original
FP64 Fisher/CG accumulators and all80 CG iterations remain unchanged.
TF32x3 is approximate arithmetic: numerical diagnostics precede paired timing;
none of these measurements alone establishes unchanged learning performance.
"""
from __future__ import annotations

import argparse
import copy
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
from torch.library import triton_op, wrap_triton
import triton
import triton.language as tl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime
from scripts import profile_q_sale_critic_v19 as restored
from scripts import benchmark_q_sale_packed_critic as diagnostics

BASE_MODULE = "cleanrl.ppo_continuous_action_q_sale_pathwise_fisher_v18"
BASE_SHA = "1a034dc7e51bed687e8e7c39d1f2f893d1ae3f4356f59eac4ceaf19b9a424a99"
RESTORE_SHA = "1eefb699bc8b891f286bf98290c628adaee6a31fbbdc976b56def5318d603841"
DIAGNOSTIC_SHA = "dc21aed57f748afeba8dc50a78819c5b3b85e471ee1b61dd4f4ce0389c95553b"
SELECTED_LAYERS = ("q1", "q2", "q4", "q5")
BASE = importlib.import_module(BASE_MODULE)


@triton.jit
def _tf32x3_mm_kernel(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                     SAM: tl.constexpr, SAK: tl.constexpr, SBK: tl.constexpr, SBN: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0)*BM+tl.arange(0, BM)
    cols = tl.program_id(1)*BN+tl.arange(0, BN)
    inner = tl.arange(0, BK)
    accumulator = tl.zeros((BM, BN), dtype=tl.float32)
    for block in range(tl.cdiv(K, BK)):
        k = block*BK+inner
        a = tl.load(A+rows[:, None]*SAM+k[None, :]*SAK,
                    mask=(rows[:, None] < M) & (k[None, :] < K), other=0.)
        b = tl.load(B+k[:, None]*SBK+cols[None, :]*SBN,
                    mask=(k[:, None] < K) & (cols[None, :] < N), other=0.)
        accumulator = tl.dot(a, b, accumulator, input_precision="tf32x3")
    tl.store(C+rows[:, None]*N+cols[None, :], accumulator,
             mask=(rows[:, None] < M) & (cols[None, :] < N))


@triton_op("cleanrl_tf32x3_v19::mm", mutates_args={})
def tf32x3_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.dtype != torch.float32 or b.dtype != torch.float32 or a.device.type != "cuda" or b.device != a.device:
        raise ValueError("TF32x3 prototype requires CUDA FP32 inputs; no dtype/device fallback")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("TF32x3 GEMM requires compatible matrices")
    m, k = a.shape
    n = b.shape[1]
    output = torch.empty((m, n), dtype=torch.float32, device=a.device)
    wrap_triton(_tf32x3_mm_kernel)[(triton.cdiv(m, 32), triton.cdiv(n, 64))](
        a, b, output, m, n, k, a.stride(0), a.stride(1), b.stride(0), b.stride(1),
        BM=32, BN=64, BK=32, num_warps=4, num_stages=3)
    return output


def _mm_context(ctx, inputs, output):
    ctx.save_for_backward(*inputs)


def _mm_backward(ctx, grad):
    a, b = ctx.saved_tensors
    return (tf32x3_mm(grad, b.T) if ctx.needs_input_grad[0] else None,
            tf32x3_mm(a.T, grad) if ctx.needs_input_grad[1] else None)


tf32x3_mm.register_autograd(_mm_backward, setup_context=_mm_context)


@triton_op("cleanrl_tf32x3_v19::linear", mutates_args={})
def tf32x3_linear(inputs: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return tf32x3_mm(inputs, weight.T)+bias


def _linear_context(ctx, inputs, output):
    ctx.save_for_backward(inputs[0], inputs[1])


def _linear_backward(ctx, grad):
    inputs, weight = ctx.saved_tensors
    # Produce contiguous weight-gradient[N,K] directly, matching nn.Linear.
    return (tf32x3_mm(grad, weight) if ctx.needs_input_grad[0] else None,
            tf32x3_mm(grad.T, inputs) if ctx.needs_input_grad[1] else None,
            grad.sum(0) if ctx.needs_input_grad[2] else None)


tf32x3_linear.register_autograd(_linear_backward, setup_context=_linear_context)


class TF32x3Linear(nn.Module):
    """Same ordinary Parameter objects and state_dict keys, no new RNG draws."""
    def __init__(self, original):
        super().__init__()
        self.weight, self.bias = original.weight, original.bias
        self.in_features, self.out_features = original.in_features, original.out_features

    def forward(self, inputs):
        return tf32x3_linear(inputs, self.weight, self.bias)


def replace_inner_layers(critic):
    before = dict(critic.named_parameters())
    for name in SELECTED_LAYERS:
        original = getattr(critic, name)
        if type(original) is not nn.Linear:
            raise TypeError(f"expected original Linear at {name}")
        setattr(critic, name, TF32x3Linear(original))
    after = dict(critic.named_parameters())
    if list(before) != list(after) or any(before[name] is not after[name] for name in before):
        raise AssertionError("selective wrapping changed Parameter identity/order")
    return critic


class SelectiveTF32x3Critic(BASE.Critic):
    def __init__(self, *shape):
        super().__init__(*shape)
        replace_inner_layers(self)


def trainer_factory(agent, buffer, args, device):
    replace_inner_layers(agent.critic)
    replace_inner_layers(agent.critic_target)
    return BASE.CriticTrainer(agent, buffer, args, device)


def compare(expected, actual, dtype=torch.float32):
    report = diagnostics.compare(expected, actual, dtype)
    report = {key.replace("packed", "candidate"): value for key, value in report.items()}
    for row in report.get("worst_violations", []):
        row["candidate"] = row.pop("packed")
    return report


def load_critic(checkpoint, shape, dtype, candidate=False):
    if candidate and dtype != torch.float32:
        raise ValueError("FP64 is the original IEEE oracle, not a custom-op fallback")
    critic = (SelectiveTF32x3Critic if candidate else BASE.Critic)(*shape).cuda().to(dtype=dtype)
    critic.load_state_dict(diagnostics.prefixed(checkpoint["agent"], "critic."))
    return critic


def state_contract(shape):
    rng = torch.random.get_rng_state()
    reference = BASE.Critic(*shape)
    after_reference = torch.random.get_rng_state()
    next_reference = BASE.Encoder(*shape)
    torch.random.set_rng_state(rng)
    candidate = SelectiveTF32x3Critic(*shape)
    after_candidate = torch.random.get_rng_state()
    next_candidate = BASE.Encoder(*shape)
    assert torch.equal(after_reference, after_candidate)
    assert list(reference.state_dict()) == list(candidate.state_dict())
    for name, value in reference.state_dict().items():
        torch.testing.assert_close(value, candidate.state_dict()[name], rtol=0, atol=0)
    for name, value in next_reference.state_dict().items():
        torch.testing.assert_close(value, next_candidate.state_dict()[name], rtol=0, atol=0)
    return {"rng_consumption_exact": True, "initial_parameters_and_next_encoder_exact": True,
            "parameter_names_order_and_shapes_unchanged": True, "cpu_forward": False}


def case_derivatives(critic, encoder, batch):
    inputs = [x.detach().to(dtype=next(critic.parameters()).dtype).clone().requires_grad_(True) for x in batch[:4]]
    targets = batch[4].to(dtype=inputs[0].dtype)
    output = graph_compile(critic)(*inputs)
    features = graph_compile(critic.features)(*inputs)
    loss = BASE.lap_huber((output-targets).abs(), 1.)
    derivatives = torch.autograd.grad(loss, (*inputs, *critic.parameters()))
    result = {"outputs": output.detach(), "features": features.detach()}
    result.update(zip(("state_gradient", "action_direct_gradient", "zsa_gradient", "zs_gradient"), derivatives[:4]))
    result.update({f"parameter_gradient__{name}": value for name, value in zip(dict(critic.named_parameters()), derivatives[4:])})
    def integrated(state, action):
        zs = encoder.zs(state)
        return critic(state, action, encoder.zsa(zs, action), zs).mean()
    integrated_value = graph_compile(integrated)(*inputs[:2])
    result.update(zip(("state_total_sale_gradient", "action_total_sale_gradient"),
                      torch.autograd.grad(integrated_value, tuple(inputs[:2]))))
    return {key: value.detach() for key, value in result.items()}


def numerical_contracts(checkpoint, shape, batch, output_dir):
    reports, raw = {}, {}
    models = {}
    for name, dtype, candidate in (("reference32", torch.float32, False),
                                   ("candidate32", torch.float32, True),
                                   ("oracle64", torch.float64, False)):
        critic = load_critic(checkpoint, shape, dtype, candidate)
        encoder = BASE.Encoder(*shape).cuda().to(dtype=dtype)
        encoder.load_state_dict(diagnostics.prefixed(checkpoint["agent"], "fixed_encoder."))
        encoder.requires_grad_(False)
        raw[name] = case_derivatives(critic, encoder, batch)
        models[name] = critic
        np.savez_compressed(output_dir/"tf32x3_numerical_arrays.npz",
                            **{f"{label}__{key}": value.cpu().numpy() for label, values in raw.items() for key, value in values.items()})
    reports["candidate32_vs_reference32"] = {key: compare(raw["reference32"][key], raw["candidate32"][key]) for key in raw["reference32"]}
    reports["against_original_float64_oracle"] = {}
    for name in ("reference32", "candidate32"):
        reports["against_original_float64_oracle"][name] = {key: {
            "relative_l2_error": diagnostics.relative_error(value.double(), raw["oracle64"][key]),
            "maximum_absolute_error": float((value.double()-raw["oracle64"][key]).abs().max().cpu())}
            for key, value in raw[name].items()}
    optimizers = {name: diagnostics.make_adam(model, checkpoint["optimizers"]["critic"]) for name, model in models.items()}
    functions = {name: diagnostics.objective_fn(model, BASE) for name, model in models.items()}
    adam = []
    for _ in range(3):
        before = {name: {key: value.detach().clone() for key, value in model.state_dict().items()} for name, model in models.items()}
        for name, model in models.items():
            optimizers[name].zero_grad(set_to_none=True)
            inputs = [x.to(dtype=next(model.parameters()).dtype) for x in batch]
            functions[name](*inputs).backward()
            optimizers[name].step()
        ref, cand = models["reference32"], models["candidate32"]
        state_reports = {key: compare(value, cand.state_dict()[key]) for key, value in ref.state_dict().items()}
        delta = {name: torch.cat([(value-before[name][key]).flatten() for key, value in model.state_dict().items()])
                 for name, model in models.items()}
        moments = {}
        for (name, left), (_, right) in zip(ref.named_parameters(), cand.named_parameters()):
            moments[name] = {key: compare(value, optimizers["candidate32"].state[right][key])
                             for key, value in optimizers["reference32"].state[left].items()}
        delta_relative = diagnostics.relative_error(delta["reference32"], delta["candidate32"])
        delta_violations = (delta["reference32"]-delta["candidate32"]).abs() > 5e-7+3e-3*delta["candidate32"].abs()
        adam.append({"parameters": state_reports, "optimizer_states": moments,
                     "update_delta": {"passed": delta_relative <= 3e-3 and not bool(delta_violations.any().cpu()),
                                      "relative_l2_error": delta_relative, "relative_l2_limit": 3e-3,
                                      "atol": 5e-7, "rtol": 3e-3,
                                      "elementwise_violations": int(delta_violations.sum().cpu()),
                                      "maximum_absolute_error": float((delta["reference32"]-delta["candidate32"]).abs().max().cpu())},
                     "candidate_delta_relative_l2_vs_float64_oracle": diagnostics.relative_error(delta["candidate32"].double(), delta["oracle64"]),
                     "reference_delta_relative_l2_vs_float64_oracle": diagnostics.relative_error(delta["reference32"].double(), delta["oracle64"])})
    reports["three_saved_moment_adam_steps"] = adam
    failures = diagnostics.failed_checks(reports)
    reports["passed"] = not failures
    reports["failed_checks"] = failures
    np.savez_compressed(output_dir/"tf32x3_numerical_arrays.npz",
                        **{f"{name}__{key}": value.cpu().numpy() for name, values in raw.items() for key, value in values.items()})
    return reports


def numerical_batch(checkpoint, shape):
    history = checkpoint["training_history"]
    observations = history["observations"][-1].cuda()
    actions = history["actions"][-1].cuda()
    targets = history["targets"][-1].cuda()
    if len(observations) != 256:
        raise ValueError("expected actual saved256-row critic minibatch")
    encoder = BASE.Encoder(*shape).cuda().requires_grad_(False)
    encoder.load_state_dict(diagnostics.prefixed(checkpoint["agent"], "fixed_encoder."))
    def features(state, action):
        zs = encoder.zs(state)
        return encoder.zsa(zs, action), zs
    with torch.no_grad():
        zsa, zs = (value.clone() for value in graph_compile(features)(observations, actions))
    return observations, actions, zsa, zs, targets


def microbenchmark(checkpoint, shape, batch, cli):
    models = {name: load_critic(checkpoint, shape, torch.float32, candidate=name == "candidate") for name in ("reference", "candidate")}
    arms = {name: diagnostics.Arm(model, diagnostics.make_adam(model, checkpoint["optimizers"]["critic"]), BASE, batch, "backward_adam")
            for name, model in models.items()}
    for arm in arms.values():
        arm.measure(32)
    rows = []
    for pair in range(cli.pairs):
        for arm in arms.values():
            arm.restore()
        order = ("reference", "candidate", "candidate", "reference") if pair % 2 == 0 else ("candidate", "reference", "reference", "candidate")
        values = [(name, arms[name].measure(cli.micro_steps)) for name in order]
        means = {name: {key: float(np.mean([value[key] for label, value in values if label == name]))
                        for key in values[0][1]} for name in arms}
        rows.append({"order": order, "values": values, "means": means,
                     "gpu_speedup": means["reference"]["gpu_stream_ms_per_step"]/means["candidate"]["gpu_stream_ms_per_step"],
                     "wall_speedup": means["reference"]["synchronized_wall_ms_per_step"]/means["candidate"]["synchronized_wall_ms_per_step"]})
    report = {"scope": "actual256-row critic loss/backward/fusedAdam with precomputed fixed SALE features and targets",
              "rows": rows, "median_gpu_speedup": float(np.median([row["gpu_speedup"] for row in rows])),
              "median_wall_speedup": float(np.median([row["wall_speedup"] for row in rows]))}
    if cli.profile:
        report["profiles"] = {name: diagnostics.profile_arm(arm, cli.output_dir/f"tf32x3_{name}_micro_trace.json") for name, arm in arms.items()}
    return report


def vector_difference(reference, candidate):
    left, right = reference.detach().double().flatten(), candidate.detach().double().flatten()
    norms = left.norm()*right.norm()
    return {"reference_norm": float(left.norm().cpu()), "candidate_norm": float(right.norm().cpu()),
            "relative_l2_error": diagnostics.relative_error(left, right),
            "cosine": float((left@right/norms).cpu()) if float(norms.cpu()) > 0 else None,
            "maximum_absolute_error": float((left-right).abs().max().cpu())}


def actor_contract(checkpoint, cli):
    actors = {}
    summaries = {}
    batch = checkpoint["audit_batch"]
    policy_obs = batch["observations"].cuda()
    critic_obs = batch["critic_observations"].cuda()
    native, old_lp = batch["native_actions"].cuda(), batch["old_logprobs"].cuda()
    old_alpha, old_beta = batch["alpha"].cuda(), batch["beta"].cuda()
    rng = torch.Generator(device="cuda").manual_seed(872301).get_state()
    for name, factory in (("reference", None), ("candidate", trainer_factory)):
        _, args, agent, _, critic_trainer = restored.restore_checkpoint(checkpoint, BASE_MODULE, factory)
        if args.actor_cg_iterations != 80:
            raise ValueError("actor comparison must preserve all80 production CG iterations")
        # The critic stays frozen throughout: this is one complete original
        # actor calculation, not reduced training or a new actor algorithm.
        actor = BASE.ActorTrainer(agent, args, torch.device("cuda"))
        generator = torch.Generator(device="cuda").manual_seed(1)
        torch.cuda.set_rng_state(rng)
        accepted = actor.train_rollout(policy_obs, native, old_lp, None, generator,
                                       critic_observations=critic_obs, old_alpha=old_alpha, old_beta=old_beta)
        actors[name] = actor
        summaries[name] = {"accepted": accepted, "report": actor.last_report,
                           "final_cuda_rng": torch.cuda.get_rng_state().cpu().tolist()}
        # Hold original critic graph/optimizer allocations alive during both
        # actor comparisons; no state is mutated by this gradient calculation.
        actor._benchmark_critic_owner = critic_trainer
    reference, candidate = actors["reference"], actors["candidate"]
    fixed_names = ("observations", "critic_observations", "hidden1", "hidden2", "softplus_slope", "aa", "bb", "cross")
    equal = {name: torch.equal(getattr(reference, name), getattr(candidate, name)) for name in fixed_names}
    equal["base_weights"] = all(torch.equal(left, right) for left, right in zip(reference.base_weights, candidate.base_weights))
    delta = candidate.cg_x-reference.cg_x
    with torch.no_grad():
        delta_fisher = reference.fisher_product(delta)+reference.args.actor_fisher_damping*delta
        base_fisher = reference.fisher_product(reference.cg_x)+reference.args.actor_fisher_damping*reference.cg_x
        delta_quadratic = float((delta@delta_fisher).cpu())
        base_quadratic = float((reference.cg_x@base_fisher).cpu())
        proposals = {}
        for name, actor in actors.items():
            proposals[name] = tuple(part.clone() for part in actor.policy_statistics(actor.observations))
        gains = {}
        seed = reference.last_report["validation_seed"]
        for proposal, (alpha, beta) in proposals.items():
            gains[proposal] = {}
            for evaluator, actor in actors.items():
                gain, sem = actor.expected_q_gain(old_alpha, old_beta, alpha, beta, seed)
                gains[proposal][evaluator] = {"estimated_q_gain": float(gain.cpu()), "paired_action_mc_se": float(sem.cpu())}
    np.savez_compressed(cli.output_dir/"tf32x3_actor_arrays.npz",
                        **{f"{name}__{key}": getattr(actor, key).detach().cpu().numpy()
                           for name, actor in actors.items() for key in ("gradient_sum", "cg_x", "probe_result")})
    # An approximate-precision actor result is descriptive, not an automatic
    # proof of safety. Preserve all original reports and no new acceptance rule.
    same_rng = summaries["reference"]["final_cuda_rng"] == summaries["candidate"]["final_cuda_rng"]
    same_decision = summaries["reference"]["accepted"] == summaries["candidate"]["accepted"]
    original_counts = all(actor.last_report["cg_replays"] == 80 and actor.last_report["gradient_passes"] == actor.args.actor_gradient_passes
                          for actor in actors.values())
    finite_actor = all(bool(torch.isfinite(actor.gradient_sum).all().cpu()) and bool(torch.isfinite(actor.cg_x).all().cpu())
                       for actor in actors.values())
    valid_metric = bool(np.isfinite(delta_quadratic) and np.isfinite(base_quadratic) and delta_quadratic >= 0 and base_quadratic > 0)
    return {"passed": same_rng and same_decision and original_counts and finite_actor and all(equal.values()) and valid_metric,
            "same_frozen_fisher_inputs_exact": equal,
            "raw_gradient": vector_difference(reference.gradient_sum, candidate.gradient_sum),
            "natural_direction": vector_difference(reference.cg_x, candidate.cg_x),
            "natural_direction_relative_damped_fisher_norm": float(np.sqrt(delta_quadratic/base_quadratic)) if valid_metric else None,
            "direction_difference_damped_fisher_quadratic": delta_quadratic,
            "reference_direction_damped_fisher_quadratic": base_quadratic,
            "same_training_rng_consumption": same_rng, "accepted_decision_equal": same_decision,
            "original_gradient_and_80cg_counts_preserved": original_counts, "finite_gradients_and_directions": finite_actor,
            "controller_results": {name: value["report"] for name, value in summaries.items()},
            "cross_scored_fixed_seed_q_gain": gains,
            "scope": "Frozen critics, original complete10-pass gradient aggregation, exact same cached Fisher,80CG and original joint-KL/gain controller; gains estimate learned Q, not environment returns."}


def burst_difference(left, right):
    report = {}
    for prefix in ("critic", "encoder", "fixed_encoder", "critic_target", "fixed_encoder_target", "actor"):
        keys = [key for key in left["agent"] if key.startswith(prefix+".")]
        report[prefix] = vector_difference(torch.cat([left["agent"][key].flatten() for key in keys]),
                                           torch.cat([right["agent"][key].flatten() for key in keys]))
    indices = (left["history"]["indices"] != right["history"]["indices"]).any(1)
    report["first_different_sample_index_step"] = int(indices.nonzero()[0].cpu()) if bool(indices.any().cpu()) else None
    report["sampled_indices_equal"] = not bool(indices.any().cpu())
    report["counters_equal"] = left["counters"] == right["counters"]
    report["target_versions_equal"] = torch.equal(left["history"]["target_versions"], right["history"]["target_versions"])
    report["cuda_rng_equal"] = torch.equal(left["rng"], right["rng"])
    report["maximum_priority_difference"] = float((left["priority"]-right["priority"]).abs().max().cpu())
    report["first_eight_target_maximum_errors"] = (left["history"]["targets"]-right["history"]["targets"]).abs().flatten(1).max(1).values[:8].cpu().tolist()
    return report


def full_burst_benchmark(checkpoint, cli):
    trainers, initial = {}, {}
    for name, factory in (("reference", None), ("candidate", trainer_factory)):
        _, _, _, _, trainer = restored.restore_checkpoint(checkpoint, BASE_MODULE, factory)
        torch.manual_seed(7001)
        trainer.capture()
        saved = restored.snapshot(trainer)
        trainer.train_rollout()  # Warm full1024-step burst, including target copies.
        restored.restore(trainer, saved)
        trainers[name], initial[name] = trainer, saved
    reference = trainers["reference"]
    restored.restore(reference, initial["reference"])
    reference.train_rollout()
    repeat1 = restored.snapshot(reference)
    restored.restore(reference, initial["reference"])
    reference.train_rollout()
    repeat2 = restored.snapshot(reference)
    self_repeat = burst_difference(repeat1, repeat2)
    del repeat1, repeat2
    final = {}
    for name, trainer in trainers.items():
        restored.restore(trainer, initial[name])
        trainer.train_rollout()
        final[name] = restored.snapshot(trainer)
    difference = burst_difference(final["reference"], final["candidate"])
    del final
    rows = []
    for pair in range(cli.pairs):
        order = ("reference", "candidate", "candidate", "reference") if pair % 2 == 0 else ("candidate", "reference", "reference", "candidate")
        values = []
        for name in order:
            restored.restore(trainers[name], initial[name])
            values.append((name, restored.timed_rollout(trainers[name])))
        means = {name: {key: float(np.mean([value[key] for label, value in values if label == name]))
                        for key in values[0][1]} for name in trainers}
        rows.append({"order": order, "values": values, "means": means,
                     "wall_speedup": means["reference"]["wall_s"]/means["candidate"]["wall_s"],
                     "gpu_speedup": means["reference"]["gpu_stream_s"]/means["candidate"]["gpu_stream_s"]})
    return {"scope": "Whole original1024-step critic+encoder/LAP/history burst with exact original64k-sampled target clock; all state/RNG restored before EACH measurement",
            "baseline_self_repeat": self_repeat, "candidate_burst_difference": difference,
            "rows": rows, "median_wall_speedup": float(np.median([row["wall_speedup"] for row in rows])),
            "median_gpu_speedup": float(np.median([row["gpu_speedup"] for row in rows]))}


def finite_json(value):
    if isinstance(value, np.generic):
        return finite_json(value.item())
    if isinstance(value, dict):
        return {key: finite_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(item) for item in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT/"runs/HalfCheetah-v4__q_sale_v18_fresh_fisher_kl003__1__1794683678/checkpoint_4013696.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"benchmarks/q_sale_v18/tf32x3")
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--micro-steps", type=int, default=512)
    parser.add_argument("--context-label", default="unspecified co-running workload")
    parser.add_argument("--contracts-only", action="store_true")
    parser.add_argument("--skip-actor-contract", action="store_true", help="defer original full actor/Fisher controller comparison")
    parser.add_argument("--benchmark-despite-parity-failure", action="store_true")
    parser.add_argument("--profile", action="store_true")
    cli = parser.parse_args()
    if cli.pairs < 3 or cli.micro_steps <= 0:
        parser.error("use at least3 paired trials and positive microbenchmark steps")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no CPU model execution fallback")
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    for path, expected in ((BASE.__file__, BASE_SHA), (restored.__file__, RESTORE_SHA), (diagnostics.__file__, DIAGNOSTIC_SHA)):
        if restored.digest(path) != expected:
            raise ValueError(f"frozen dependency changed: {path}")
    checkpoint = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint["implementation_sha256"] != BASE_SHA:
        raise ValueError("checkpoint does not belong to frozen v18")
    state = checkpoint["agent"]
    state_dim = state["actor.0.weight"].shape[1]
    shape = (state_dim, state["critic.q01.weight"].shape[1]-state_dim,
             state["encoder.zs3.weight"].shape[0], state["critic.q3.weight"].shape[1])
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"script_sha256": restored.digest(__file__), "baseline_sha256": BASE_SHA,
              "restore_helper_sha256": RESTORE_SHA, "numerical_helper_sha256": DIAGNOSTIC_SHA,
              "checkpoint": str(cli.checkpoint.resolve()), "checkpoint_sha256": restored.digest(cli.checkpoint),
              "selected_layers": SELECTED_LAYERS, "context_label": cli.context_label,
              "critic_shape_state_action_sale_hidden": shape,
              "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "triton": str(triton.__version__),
              "precision": {"global_matmul": torch.get_float32_matmul_precision(), "global_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                            "selected_linear_forward_dx_dw": "explicit tl.dot input_precision=tf32x3, FP32 accumulation/output",
                            "parameters_Adam_bias_nonlinear_loss": "original FP32", "actor_Fisher": "original v18; FP64 accumulators/CG vectors and all80 iterations"},
              "kernel": {"block_m": 32, "block_n": 64, "block_k": 32, "warps": 4, "stages": 3},
              "initialization_contract": state_contract(shape), "integration_eligible": False,
              "requested_contracts_passed": False,
              "numerical_batch_provenance": "matched training_history.observations[-1], actions[-1], targets[-1]; fixed SALE features computed from current checkpoint as in CriticTrainer",
              "adam_validation": "loaded actual critic moments; compare parameters, moments, and actual per-step update deltas for3steps, plus original FP64 oracle",
              "limits": ["Approximate GEMM arithmetic; numerical comparison does not establish equal returns or long-run stochastic trajectories.",
                         "FP64 oracle is the original IEEE model. The custom kernel accepts FP32 only; no fake FP64 custom-kernel parity is claimed.",
                         "Only inner critic/target-critic GEMMs change; raw input/readout, encoder, actor/Fisher, target cadence, minibatches and learning rates remain v18.",
                         "Full-burst numerical divergence is compared with baseline self-repeat; LAP index divergence alone does not identify an implementation bug."]}
    output = cli.output_dir/"tf32x3_benchmark.json"
    def save():
        output.write_text(json.dumps(finite_json(report), indent=2, allow_nan=False)+"\n")
    save()
    try:
        batch = numerical_batch(checkpoint, shape)
        # Validate operator registration independently of floating-point closeness.
        x = torch.randn(256, shape[3], device="cuda", requires_grad=True)
        w = torch.randn(shape[3], shape[3], device="cuda", requires_grad=True)
        b = torch.randn(shape[3], device="cuda", requires_grad=True)
        report["operator_checks"] = torch.library.opcheck(tf32x3_linear, (x, w, b),
            test_utils=("test_schema", "test_autograd_registration", "test_faketensor"))
        save()
        report["numerical_contracts"] = numerical_contracts(checkpoint, shape, batch, cli.output_dir)
        save()
        if not cli.skip_actor_contract:
            report["frozen_critic_actor_contract"] = actor_contract(checkpoint, cli)
            save()
        report["requested_contracts_passed"] = report["numerical_contracts"]["passed"] and (
            cli.skip_actor_contract or bool(report.get("frozen_critic_actor_contract", {}).get("passed")))
        report["integration_eligible"] = report["numerical_contracts"]["passed"] and bool(report.get("frozen_critic_actor_contract", {}).get("passed"))
        save()
        if not report["requested_contracts_passed"] and (cli.contracts_only or not cli.benchmark_despite_parity_failure):
            raise SystemExit(2)
        if not cli.contracts_only:
            report["diagnostic_timing_despite_failed_parity"] = not report["requested_contracts_passed"]
            report["microbenchmark"] = microbenchmark(checkpoint, shape, batch, cli)
            save()
            report["full_critic_burst"] = full_burst_benchmark(checkpoint, cli)
            save()
    except Exception as error:
        report["runtime_error"] = {"type": type(error).__name__, "message": str(error)}
        save()
        raise
    print(json.dumps({"output": str(output), "integration_eligible": report["integration_eligible"],
                      "numerical_contracts_passed": report["numerical_contracts"]["passed"]}), flush=True)
    if not report["requested_contracts_passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
