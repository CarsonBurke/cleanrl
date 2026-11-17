"""Paired checkpoint-restored whole-critic-burst benchmark, queued through mlq.

Alternating ABBA pairs compare each dispatch/cache candidate with frozen V18.
All arms perform 1024 SGD steps, identical target cadence and sampling budgets.
Feature caching changes GEMM batch shape, so roundoff can change LAP decisions;
report exact RNG/index parity separately from numerical state differences.
"""
from __future__ import annotations
import argparse
import importlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from cleanrl.shared.runtime import configure_runtime
from scripts.profile_q_sale_critic_v19 import digest, restore_checkpoint, snapshot, restore, timed_rollout


def live_state(trainer):
    return {"agent": trainer.agent.state_dict(), "history": trainer.history, "priority": trainer.buffer.priority,
            "counters": {key: getattr(trainer, key) for key in ("updates", "sampled_examples", "next_target_update", "target_version")}}


def state_difference(left, right):
    output = {}
    for name in ("critic", "encoder", "fixed_encoder", "critic_target", "fixed_encoder_target"):
        keys = [key for key in left["agent"] if key.startswith(name+".")]
        output[name+"_max_abs"] = max((float((left["agent"][key]-right["agent"][key]).abs().max()) for key in keys), default=0.)
    lh, rh = left["history"], right["history"]
    index_difference = (lh["indices"] != rh["indices"]).any(1)
    target_difference = (lh["targets"]-rh["targets"]).abs().flatten(1).amax(1)
    output["indices_equal"] = not bool(index_difference.any())
    output["first_different_index_step"] = int(index_difference.nonzero()[0]) if index_difference.any() else None
    output["first_target_difference_gt_1e_5_step"] = int((target_difference > 1e-5).nonzero()[0]) if (target_difference > 1e-5).any() else None
    output["first_eight_step_target_max_abs"] = target_difference[:8].cpu().tolist()
    output["first_step_indices_baseline"] = lh["indices"][0, :16].cpu().tolist()
    output["first_step_indices_candidate"] = rh["indices"][0, :16].cpu().tolist()
    output["target_versions_equal"] = bool(torch.equal(lh["target_versions"], rh["target_versions"]))
    output["targets_max_abs"] = float(target_difference.max())
    output["priorities_max_abs"] = float((left["priority"]-right["priority"]).abs().max())
    output["counters_equal"] = left["counters"] == right["counters"]
    return output


def difference(left, right):
    return state_difference(live_state(left), live_state(right))


def frozen_loss_comparison(reference, candidate, reference_module, candidate_module, initial_rng):
    count = reference.args.critic_batch_size
    indices = torch.arange(count, device="cuda") % reference.buffer.size
    rows = reference.buffer.data[indices]
    arguments = reference_module.normalize_rows(rows, reference.buffer.fields, reference.obs_means,
                                               reference.obs_scales, reference.reward_scales)
    if candidate.args.critic_feature_cache:
        candidate.refresh_feature_cache(refresh_policy=True)
    output = {}
    for mode in ("eager", "compiled"):
        records = []
        for trainer in (reference, candidate):
            torch.cuda.set_rng_state(initial_rng)
            fn = trainer.critic_loss_fn if mode == "compiled" else (
                trainer._cached_critic_loss if getattr(trainer.args, "critic_feature_cache", False) else trainer._critic_loss)
            inputs = (*arguments, indices) if getattr(trainer.args, "critic_feature_cache", False) else arguments
            values = fn(*inputs)
            gradient = torch.cat([value.flatten() for value in torch.autograd.grad(values[0], trainer.critic_parameters)])
            records.append(([value.detach().clone() for value in values], gradient.detach().clone(), torch.cuda.get_rng_state()))
        left, right = records
        output[mode] = {"loss_baseline": float(left[0][0]), "loss_candidate": float(right[0][0]),
                        "targets_max_abs": float((left[0][2]-right[0][2]).abs().max()),
                        "bootstrap_max_abs": float((left[0][5]-right[0][5]).abs().max()),
                        "prediction_max_abs": float((left[0][3]-right[0][3]).abs().max()),
                        "gradient_relative_l2": float((left[1]-right[1]).norm()/left[1].norm().clamp_min(1e-30)),
                        "gradient_max_abs": float((left[1]-right[1]).abs().max()),
                        "rng_equal": bool(torch.equal(left[2], right[2]))}
    return output


def optimizer_difference(reference, candidate):
    output = {}
    for name in ("critic", "encoder"):
        left, right = getattr(reference, name+"_optimizer"), getattr(candidate, name+"_optimizer")
        maxima = {}
        for lparam, rparam in zip(left.param_groups[0]["params"], right.param_groups[0]["params"]):
            for key, value in left.state[lparam].items():
                if isinstance(value, torch.Tensor):
                    maxima[key] = max(maxima.get(key, 0.), float((value-right.state[rparam][key]).abs().max()))
        output[name] = maxima
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"benchmarks/q_sale_v19/critic_candidates")
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--candidates", default="block1,block16,cache1,cache16")
    cli = parser.parse_args()
    if cli.pairs < 2:
        parser.error("at least two ABBA pairs required")
    choices = {"block16": (False, 16), "cache1": (True, 1), "cache16": (True, 16),
               "block1": (False, 1), "cache32": (True, 32), "autotune1": (False, 1), "autotune_cache1": (True, 1)}
    names = cli.candidates.split(",")
    if any(name not in choices for name in names):
        parser.error("unknown candidate")
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; queue through mlq")
    checkpoint = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    reference_module = importlib.import_module("cleanrl.ppo_continuous_action_q_sale_pathwise_fisher_v18")
    candidate_module = importlib.import_module("cleanrl.ppo_continuous_action_q_sale_pathwise_fisher_fast_v19")
    if checkpoint["implementation_sha256"] != digest(reference_module.__file__):
        raise ValueError("checkpoint implementation differs from frozen baseline")
    _, _, _, _, reference = restore_checkpoint(checkpoint, reference_module.__name__)
    torch.manual_seed(7001)
    reference.capture()
    reference_initial = snapshot(reference)
    reference.train_rollout()
    restore(reference, reference_initial); reference.train_rollout()
    repeat_first = snapshot(reference)
    restore(reference, reference_initial); reference.train_rollout()
    repeat_second = snapshot(reference)
    self_repeat = state_difference(repeat_first, repeat_second)
    self_repeat["rng_equal"] = bool(torch.equal(repeat_first["rng"], repeat_second["rng"]))
    repeat_optimizers = {}
    for optimizer in ("encoder_optimizer", "critic_optimizer"):
        maxima = {}
        for index, values in repeat_first[optimizer]["state"].items():
            for key, value in values.items():
                if isinstance(value, torch.Tensor):
                    maxima[key] = max(maxima.get(key, 0.), float((value-repeat_second[optimizer]["state"][index][key]).abs().max()))
        repeat_optimizers[optimizer] = maxima
    self_repeat["optimizers"] = repeat_optimizers
    print(json.dumps({"baseline_self_repeat": self_repeat}), flush=True)
    del repeat_first, repeat_second
    report = {"checkpoint": str(cli.checkpoint.resolve()), "checkpoint_sha256": digest(cli.checkpoint),
              "baseline_sha256": digest(reference_module.__file__), "candidate_sha256": digest(candidate_module.__file__),
              "benchmark_sha256": digest(__file__), "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
              "samples_per_burst": reference.args.critic_batch_size*reference.args.critic_updates_per_rollout,
              "measurement_scope": "Component wall/CPU/GPU burst timings under the actual concurrent machine workload; ABBA restores model/moments/data/priorities/counters/RNG before every run. No end-to-end or aggregate-SPS claim.",
              "baseline_self_repeat": self_repeat, "candidates": {}}
    original_compile = candidate_module.graph_compile
    for name in names:
        construction_start = time.perf_counter()
        autotune = name.startswith("autotune")
        if autotune:
            candidate_module.graph_compile = lambda fn: torch.compile(fn, fullgraph=True, dynamic=False, options={
                "triton.cudagraphs": False, "max_autotune": True, "max_autotune_gemm": True,
                "max_autotune_gemm_backends": "ATEN,TRITON"})
        else:
            candidate_module.graph_compile = original_compile
        cache, block = choices[name]
        def create(agent, buffer, args, device):
            args.critic_feature_cache, args.critic_graph_block_size = cache, block
            return candidate_module.CriticTrainer(agent, buffer, args, device)
        _, _, _, _, candidate = restore_checkpoint(checkpoint, candidate_module.__name__, create)
        torch.cuda.set_rng_state(reference_initial["rng"])
        candidate.capture()
        candidate_initial = snapshot(candidate)
        construction_s = time.perf_counter()-construction_start
        candidate_module.graph_compile = original_compile
        candidate.train_rollout()
        restore(reference, reference_initial); restore(candidate, candidate_initial)
        if cache:
            candidate.refresh_feature_cache(refresh_policy=True)
        frozen_loss = frozen_loss_comparison(reference, candidate, reference_module, candidate_module, reference_initial["rng"])
        restore(reference, reference_initial); restore(candidate, candidate_initial)
        if cache:
            candidate.refresh_feature_cache(refresh_policy=True)
        before_step = difference(reference, candidate)
        torch.cuda.set_rng_state(reference_initial["rng"]); reference.graph.replay()
        one_reference_rng = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(reference_initial["rng"]); candidate.graph.replay()
        one_candidate_rng = torch.cuda.get_rng_state()
        torch.cuda.synchronize()
        single_step = difference(reference, candidate)
        single_step["rng_equal"] = bool(torch.equal(one_reference_rng, one_candidate_rng))
        single_step["optimizers"] = optimizer_difference(reference, candidate)
        rows = []
        for pair in range(cli.pairs):
            for label, trainer, state in (("baseline", reference, reference_initial),
                                          ("candidate", candidate, candidate_initial),
                                          ("candidate", candidate, candidate_initial),
                                          ("baseline", reference, reference_initial)):
                restore(trainer, state)
                timing = timed_rollout(trainer)
                rows.append({"pair": pair, "arm": label, **timing})
        # Identical initial RNG means an index comparison is meaningful even
        # when floating-point feature batching changes later priority values.
        restore(reference, reference_initial); reference.train_rollout()
        reference_rng = torch.cuda.get_rng_state()
        restore(candidate, candidate_initial); candidate.train_rollout()
        candidate_rng = torch.cuda.get_rng_state()
        torch.cuda.synchronize()
        parity = difference(reference, candidate)
        parity["rng_equal"] = bool(torch.equal(reference_rng, candidate_rng))
        baseline = np.asarray([row["wall_s"] for row in rows if row["arm"] == "baseline"])
        optimized = np.asarray([row["wall_s"] for row in rows if row["arm"] == "candidate"])
        pair_ratios = []
        for pair in range(cli.pairs):
            base_mean = np.mean([row["wall_s"] for row in rows if row["pair"] == pair and row["arm"] == "baseline"])
            candidate_mean = np.mean([row["wall_s"] for row in rows if row["pair"] == pair and row["arm"] == "candidate"])
            pair_ratios.append(float(base_mean/candidate_mean))
        report["candidates"][name] = {"feature_cache": cache, "graph_block_size": block, "autotune": autotune,
            "construction_capture_s": construction_s, "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "matmul_precision": torch.get_float32_matmul_precision(), "timings": rows,
            "baseline_wall_median_s": float(np.median(baseline)), "candidate_wall_median_s": float(np.median(optimized)),
            "median_wall_speedup": float(np.median(baseline)/np.median(optimized)),
            "mean_wall_speedup": float(np.mean(baseline)/np.mean(optimized)),
            "baseline_wall_mean_s": float(np.mean(baseline)), "candidate_wall_mean_s": float(np.mean(optimized)),
            "abba_pair_mean_speedups": pair_ratios, "parity": parity,
            "candidate_graph_launches": candidate.last_graph_launches,
            "frozen_input_loss_gradient": frozen_loss, "before_step_parity": before_step, "single_step_parity": single_step,
            "full_burst_optimizer_difference": optimizer_difference(reference, candidate)}
        print(json.dumps({"candidate": name, **{key: value for key, value in report["candidates"][name].items() if key != "timings"}}), flush=True)
        del candidate, candidate_initial
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    (cli.output_dir/"critic_candidates.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps({"output": str(cli.output_dir)}), flush=True)


if __name__ == "__main__":
    main()
