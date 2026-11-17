"""Checkpoint-restored CUDA critic attribution; queue all execution through mlq.

Measures the actual warmed single-step graph burst. External CUDA event nodes
then attribute one graph replay's sections; that diagnostic synchronizes after
individual replays and is not a throughput estimate. Saved postfit models,
Adam state, raw fresh data, priorities and normalizers are restored. This is a
new continuation workload, not a reconstruction of historical SGD samples.
"""
from __future__ import annotations
import argparse
import copy
from dataclasses import fields
import hashlib
import importlib
import json
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gymnasium as gym
import numpy as np
import torch
from torch import nn
from cleanrl.shared.graph_step import capture_steps
from cleanrl.shared.runtime import configure_runtime


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime+usage.ru_stime


def cuda(value, dtype=None):
    return torch.as_tensor(value, device="cuda", dtype=dtype)


def clone_state(value):
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        return {key: clone_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [clone_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(clone_state(item) for item in value)
    return copy.deepcopy(value)


def restore_checkpoint(checkpoint, module_name, trainer_class=None):
    module = importlib.import_module(module_name)
    allowed = {field.name for field in fields(module.Args)}
    args = module.validate_args(module.Args(**{k: v for k, v in checkpoint["args"].items() if k in allowed}))
    if args.critic_data != "fresh":
        raise ValueError("Full replay contents were not saved; use a fresh-data checkpoint")
    state, batch = checkpoint["agent"], checkpoint["audit_batch"]
    spaces = SimpleNamespace(single_observation_space=gym.spaces.Box(-np.inf, np.inf, (state["actor.0.weight"].shape[1],), np.float32),
                             single_action_space=gym.spaces.Box(state["action_low"].numpy(), state["action_high"].numpy(), dtype=np.float32))
    agent = module.Agent(spaces, args).cuda()
    agent.load_state_dict(state)
    behavior = (checkpoint.get("actor_q_snapshot") or {}).get("actor")
    if behavior is None:
        raise ValueError("A matched behavior actor is required for the restored critic policy")
    agent.actor.load_state_dict(behavior)
    buffer = module.LAPBuffer(args.batch_size, agent.state_dim, agent.action_dim, torch.device("cuda"))
    source = {key: cuda(value).reshape(args.num_steps, args.num_envs, -1) for key, value in batch.items()
              if key in buffer.fields and key not in {"terminations", "truncations"}}
    terminations = cuda(batch["terminations"]).view(args.num_steps, args.num_envs)
    truncations = cuda(batch["truncations"]).view(args.num_steps, args.num_envs)
    buffer.add(source, terminations, truncations, fresh=True)
    buffer.priority[:buffer.size].copy_(cuda(checkpoint["data_priorities"]))
    buffer.max_priority.copy_(buffer.priority.max())
    trainer = (trainer_class or module.CriticTrainer)(agent, buffer, args, torch.device("cuda"))
    for key, optimizer in (("critic", trainer.critic_optimizer), ("encoder", trainer.encoder_optimizer)):
        optimizer.load_state_dict(checkpoint["optimizers"][key])
    normalizers = checkpoint["normalizers"]
    trainer.obs_means.copy_(cuda(normalizers["obs_means"], torch.float32))
    trainer.obs_scales.copy_(cuda(np.sqrt(normalizers["obs_variances"]+1e-8), torch.float32))
    trainer.reward_scales.copy_(cuda(np.sqrt(normalizers["reward_variances"]+1e-8), torch.float32))
    bounds = checkpoint["target_bounds"]
    for name, key in (("min_target", "minimum"), ("max_target", "maximum"),
                      ("running_min", "running_minimum"), ("running_max", "running_maximum")):
        getattr(trainer, name).copy_(cuda(bounds[key]))
    counters = checkpoint["counters"]
    trainer.updates = counters["critic_updates"]
    trainer.sampled_examples = counters["sampled_examples"]
    trainer.target_version = counters["target_version"]
    trainer.next_target_update = counters["next_target_update"]
    trainer.version_tensor.fill_(trainer.target_version)
    return module, args, agent, buffer, trainer


def snapshot(trainer):
    tensor_names = ("obs_means", "obs_scales", "reward_scales", "min_target", "max_target", "running_min", "running_max",
                    "metrics", "history_position", "version_tensor")
    return {"agent": clone_state(trainer.agent.state_dict()),
            "encoder_optimizer": clone_state(trainer.encoder_optimizer.state_dict()),
            "critic_optimizer": clone_state(trainer.critic_optimizer.state_dict()),
            "tensors": {key: getattr(trainer, key).clone() for key in tensor_names},
            "history": clone_state(trainer.history), "priority": trainer.buffer.priority.clone(),
            "max_priority": trainer.buffer.max_priority.clone(),
            "counters": {key: getattr(trainer, key) for key in ("updates", "sampled_examples", "target_version", "next_target_update")},
            "rng": torch.cuda.get_rng_state()}


def restore(trainer, state):
    trainer.agent.load_state_dict(state["agent"])
    # Preserve tensor storage captured by fused Adam and the graph.
    for name in ("encoder", "critic"):
        optimizer = getattr(trainer, name+"_optimizer")
        saved = state[name+"_optimizer"]
        for group, previous in zip(optimizer.param_groups, saved["param_groups"]):
            for parameter, index in zip(group["params"], previous["params"]):
                for key, value in saved["state"][index].items():
                    if isinstance(value, torch.Tensor):
                        optimizer.state[parameter][key].copy_(value)
    with torch.no_grad():
        for key, value in state["tensors"].items():
            getattr(trainer, key).copy_(value)
        for key, value in state["history"].items():
            trainer.history[key].copy_(value)
        trainer.buffer.priority.copy_(state["priority"])
        trainer.buffer.max_priority.copy_(state["max_priority"])
    for key, value in state["counters"].items():
        setattr(trainer, key, value)
    torch.cuda.set_rng_state(state["rng"])


def timed_rollout(trainer):
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    wall, cpu = time.perf_counter(), cpu_seconds()
    begin.record()
    trainer.train_rollout()
    end.record(); end.synchronize()
    return {"wall_s": time.perf_counter()-wall, "cpu_s": cpu_seconds()-cpu,
            "gpu_stream_s": begin.elapsed_time(end)/1000}


def section_trainer(base, module):
    class SectionTrainer(base):
        section_names = ("lap_sample_normalize", "diagnostic_weight_snapshots", "encoder_forward", "encoder_backward_norm",
                         "encoder_adam", "critic_target_forward_beta", "critic_backward_norm", "critic_adam",
                         "priorities_ranges_metrics", "history_writes")
        def __init__(self, *args):
            super().__init__(*args)
            self.section_events = [torch.cuda.Event(enable_timing=True, external=True) for _ in range(len(self.section_names)+1)]

        def _step(self):
            event = self.section_events
            event[0].record()
            rows, indices, probabilities = self.buffer.sample(self.args.critic_batch_size)
            observations, actions, next_observations, rewards, terminations = module.normalize_rows(
                rows, self.buffer.fields, self.obs_means, self.obs_scales, self.reward_scales)
            event[1].record()
            encoder_before = self.agent.encoder.zs3.weight.detach().clone()
            critic_before = self.agent.critic.head_weight.detach().clone()
            event[2].record()
            self.encoder_optimizer.zero_grad(set_to_none=False)
            encoder_loss = self.encoder_loss_fn(observations, actions, next_observations)
            event[3].record()
            encoder_loss.backward()
            encoder_norm = nn.utils.get_total_norm([p.grad for p in self.encoder_parameters if p.grad is not None], foreach=True)
            event[4].record()
            self.encoder_optimizer.step()
            event[5].record()
            self.critic_optimizer.zero_grad(set_to_none=False)
            critic_loss, td, targets, prediction, clip_fraction, bootstrap_before, bootstrap_after = self.critic_loss_fn(
                observations, actions, next_observations, rewards, terminations)
            event[6].record()
            critic_loss.backward()
            critic_norm = nn.utils.get_total_norm([p.grad for p in self.critic_parameters if p.grad is not None], foreach=True)
            event[7].record()
            self.critic_optimizer.step()
            event[8].record()
            with torch.no_grad():
                absolute_td = td.max(1).values
                priorities = absolute_td.clamp_min(self.args.min_priority).pow(self.args.lap_alpha)
                self.buffer.update_priorities(indices, priorities)
                torch.maximum(self.buffer.max_priority, priorities.max(), out=self.buffer.max_priority)
                torch.minimum(self.running_min, targets.min(), out=self.running_min)
                torch.maximum(self.running_max, targets.max(), out=self.running_max)
                metrics = torch.stack((encoder_loss.detach(), critic_loss.detach(), prediction.mean(), targets.mean(), td.mean(),
                    (absolute_td <= self.args.min_priority).float().mean(), (td >= self.args.min_priority).float().mean(), clip_fraction,
                    encoder_norm, critic_norm, encoder_norm, critic_norm,
                    (self.agent.critic.head_weight-critic_before).square().mean().sqrt(),
                    (self.agent.encoder.zs3.weight-encoder_before).square().mean().sqrt()))
                self.metrics.copy_(metrics)
                event[9].record()
                for name, value in (("observations", observations), ("actions", actions), ("next_observations", next_observations),
                    ("rewards", rewards), ("terminations", terminations), ("targets", targets),
                    ("bootstrap_before_clip", bootstrap_before), ("bootstrap_after_clip", bootstrap_after),
                    ("probabilities", probabilities), ("indices", indices), ("clusters", rows[:, self.buffer.fields["clusters"]])):
                    self.history[name].index_copy_(0, self.history_position, value.detach().unsqueeze(0))
                self.history["target_versions"].index_copy_(0, self.history_position, self.version_tensor)
                self.history_position.add_(1).remainder_(self.args.critic_updates_per_rollout)
                event[10].record()
    return SectionTrainer


def kernel_category(name):
    name = name.lower()
    if any(term in name for term in ("cumsum", "scan", "cub::")):
        return "lap_scan"
    if "searchsorted" in name or "binary_search" in name:
        return "lap_searchsorted"
    if any(term in name for term in ("dirichlet", "gamma")):
        return "beta_sampling"
    if any(term in name for term in ("gemm", "cublas", "cutlass", "matmul")):
        return "matrix_kernels"
    if "adam" in name:
        return "adam"
    if any(term in name for term in ("index", "gather", "scatter")):
        return "indexing_history_priority_mix"
    if "triton" in name:
        return "compiled_fused_other"
    return "other"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--module", default="cleanrl.ppo_continuous_action_q_sale_pathwise_fisher_v18")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"benchmarks/q_sale_v19/critic_profile")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--section-replays", type=int, default=64)
    parser.add_argument("--trace-replays", type=int, default=32)
    cli = parser.parse_args()
    if min(cli.repetitions, cli.section_replays, cli.trace_replays) < 1:
        parser.error("all measurement budgets must be positive")
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; queue execution through mlq")
    torch.manual_seed(1)
    checkpoint = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    module = importlib.import_module(cli.module)
    if checkpoint["implementation_sha256"] != digest(module.__file__):
        raise ValueError("source does not match the checkpoint implementation")
    _, args, _, _, trainer = restore_checkpoint(checkpoint, cli.module)
    trainer.capture()
    initial = snapshot(trainer)
    trainer.train_rollout()  # settle warmed kernels before timing; restore afterward
    timings = []
    for _ in range(cli.repetitions):
        restore(trainer, initial)
        timings.append(timed_rollout(trainer))
    restore(trainer, initial)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                                record_shapes=False, with_stack=False) as profile:
        with torch.profiler.record_function("warmed_single_step_graph_replays"):
            for _ in range(cli.trace_replays):
                trainer.graph.replay()
        torch.cuda.synchronize()
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    profile.export_chrome_trace(str(cli.output_dir/"critic_trace.json"))
    (cli.output_dir/"critic_operators.txt").write_text(profile.key_averages().table(sort_by="self_cuda_time_total", row_limit=80))
    kernels, categories = [], {}
    for event in profile.events():
        if str(event.device_type).endswith("CUDA"):
            duration = event.time_range.elapsed_us()
            category = kernel_category(event.name)
            categories[category] = categories.get(category, 0.)+duration
            kernels.append({"name": event.name, "duration_us": duration, "category": category})
    SectionTrainer = section_trainer(module.CriticTrainer, module)
    _, _, _, _, instrumented = restore_checkpoint(checkpoint, cli.module, SectionTrainer)
    torch.cuda.set_rng_state(initial["rng"])
    instrumented.capture()
    section_initial = snapshot(instrumented)
    instrumented_timing = timed_rollout(instrumented)
    restore(instrumented, section_initial)
    section_samples = {name: [] for name in instrumented.section_names}
    for _ in range(cli.section_replays):
        instrumented.graph.replay()
        instrumented.section_events[-1].synchronize()
        for index, name in enumerate(instrumented.section_names):
            section_samples[name].append(instrumented.section_events[index].elapsed_time(instrumented.section_events[index+1])*1000)
    report = {"checkpoint": str(cli.checkpoint.resolve()), "checkpoint_sha256": digest(cli.checkpoint),
              "source": str(module.__file__), "source_sha256": digest(module.__file__), "profiler_sha256": digest(__file__),
              "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "seed": 1,
              "sample_count_per_burst": args.critic_updates_per_rollout*args.critic_batch_size,
              "updates_per_burst": args.critic_updates_per_rollout, "data_rows": args.batch_size,
              "warmed_bursts": timings, "instrumented_burst": instrumented_timing,
              "section_us": {key: {"mean": float(np.mean(values)), "median": float(np.median(values)), "samples": len(values)}
                             for key, values in section_samples.items()},
              "trace_kernel_cuda_us_by_heuristic_category": categories, "trace_kernel_count": len(kernels),
              "restore_scope": "Saved postfit models/Adam/targets/bounds/counters/raw fresh data/priorities/end normalizers; actor reset to saved behavior. A new continuation workload, not historical replay.",
              "unsaved_state": "buffer.max_priority reconstructed as current saved-priority max; it does not affect sampling or SGD while no new rows are added.",
              "measurement_scope": "Full warmed burst wall/CPU/GPU stream timings are throughput evidence under current co-run conditions. Section replay timings synchronize each marked graph and include external-event overhead; kernel categories are name heuristics, not exact stage attribution."}
    (cli.output_dir/"critic_profile.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (cli.output_dir/"critic_kernels.json").write_text(json.dumps(kernels, indent=2))
    print(json.dumps({"output": str(cli.output_dir), "warmed_wall_s": [row["wall_s"] for row in timings],
                      "sections_us": {key: value["mean"] for key, value in report["section_us"].items()}}), flush=True)


if __name__ == "__main__":
    main()
