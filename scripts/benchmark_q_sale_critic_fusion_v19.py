"""Measure compiled critic bookkeeping without changing the learning budget.

Run through mlq. Sampling keeps its CUDA random draw outside compilation;
all optimizer steps, target refreshes, metrics and audit history are retained.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

# Keep this benchmark reproducible while the untrained production V19 evolves.
SPEC = importlib.util.spec_from_file_location("_q_sale_fisher_fast_ab6f25a0", ROOT/"scripts/.q_sale_fisher_fast_ab6f25a0.py")
candidate = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = candidate
SPEC.loader.exec_module(candidate)
if candidate.IMPLEMENTATION_SHA256 != "ab6f25a0c73527798ba887d6c3ef319124d54152312d9d7ef66700d41aee1c0a":
    raise RuntimeError("frozen candidate changed")
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime
from scripts.benchmark_q_sale_critic_fast_v19 import difference, optimizer_difference
from scripts.profile_q_sale_critic_v19 import digest, restore, restore_checkpoint, snapshot, timed_rollout


class FusedCriticTrainer(candidate.CriticTrainer):
    def __init__(self, *args, fuse_sample=True, fuse_finish=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.fuse_sample, self.fuse_finish = fuse_sample, fuse_finish
        self.sample_fn = graph_compile(self._sample_rows) if fuse_sample else None
        self.finish_fn = graph_compile(self._finish) if fuse_finish else self._finish

    def _sample_rows(self, uniforms):
        cumulative = self.buffer.priority.cumsum(0)
        total = cumulative.gather(0, self.buffer.last).squeeze(0)
        indices = torch.searchsorted(cumulative, uniforms*total, right=True)
        indices = torch.minimum(indices, self.buffer.last)
        rows = self.buffer.data[indices]
        normalized = candidate.normalize_rows(rows, self.buffer.fields, self.obs_means,
                                              self.obs_scales, self.reward_scales)
        return rows, indices, self.buffer.priority[indices]/total, normalized

    @torch.no_grad()
    def _finish(self, rows, indices, probabilities, observations, actions, next_observations,
                rewards, terminations, encoder_loss, critic_loss, td, targets, prediction,
                clip_fraction, bootstrap_before, bootstrap_after, encoder_before, critic_before,
                encoder_norm, critic_norm):
        absolute_td = td.max(1).values
        priorities = absolute_td.clamp_min(self.args.min_priority).pow(self.args.lap_alpha)
        self.buffer.update_priorities(indices, priorities)
        torch.maximum(self.buffer.max_priority, priorities.max(), out=self.buffer.max_priority)
        torch.minimum(self.running_min, targets.min(), out=self.running_min)
        torch.maximum(self.running_max, targets.max(), out=self.running_max)
        self.metrics.copy_(torch.stack((
            encoder_loss, critic_loss, prediction.mean(), targets.mean(), td.mean(),
            (absolute_td <= self.args.min_priority).float().mean(),
            (td >= self.args.min_priority).float().mean(), clip_fraction,
            encoder_norm, critic_norm, encoder_norm, critic_norm,
            (self.agent.critic.head_weight-critic_before).square().mean().sqrt(),
            (self.agent.encoder.zs3.weight-encoder_before).square().mean().sqrt(),
        )))
        self.metrics_accumulator.add_(self.metrics)
        for name, value in (("observations", observations), ("actions", actions),
                            ("next_observations", next_observations), ("rewards", rewards),
                            ("terminations", terminations), ("targets", targets),
                            ("bootstrap_before_clip", bootstrap_before), ("bootstrap_after_clip", bootstrap_after),
                            ("probabilities", probabilities), ("indices", indices),
                            ("clusters", rows[:, self.buffer.fields["clusters"]])):
            self.history[name].index_copy_(0, self.history_position, value.detach().unsqueeze(0))
        self.history["target_versions"].index_copy_(0, self.history_position, self.version_tensor)
        self.history_position.add_(1).remainder_(self.args.critic_updates_per_rollout)

    def _step(self):
        if self.sample_fn is None:
            rows, indices, probabilities = self.buffer.sample(self.args.critic_batch_size)
            normalized = candidate.normalize_rows(rows, self.buffer.fields, self.obs_means,
                                                   self.obs_scales, self.reward_scales)
        else:
            uniforms = torch.rand(self.args.critic_batch_size, device=self.metrics.device)
            rows, indices, probabilities, normalized = self.sample_fn(uniforms)
        observations, actions, next_observations, rewards, terminations = normalized
        encoder_before = self.agent.encoder.zs3.weight.detach().clone()
        critic_before = self.agent.critic.head_weight.detach().clone()
        self.encoder_optimizer.zero_grad(set_to_none=False)
        encoder_loss = self.encoder_loss_fn(observations, actions, next_observations)
        encoder_loss.backward()
        self.encoder_optimizer.step()
        self.critic_optimizer.zero_grad(set_to_none=False)
        inputs = (observations, actions, next_observations, rewards, terminations)
        if self.args.critic_feature_cache:
            inputs = (*inputs, indices)
        critic_loss, td, targets, prediction, clipped_fraction, before, after = self.critic_loss_fn(*inputs)
        critic_loss.backward()
        self.critic_optimizer.step()
        # Preserve C++'s horizontally batched gradient-norm kernels. Compiling
        # one reduction per parameter increased the measured kernel count.
        encoder_norm = torch.nn.utils.get_total_norm([p.grad for p in self.encoder_parameters], foreach=True)
        critic_norm = torch.nn.utils.get_total_norm([p.grad for p in self.critic_parameters], foreach=True)
        self.finish_fn(rows, indices, probabilities, observations, actions, next_observations,
                       rewards, terminations, encoder_loss.detach(), critic_loss.detach(), td,
                       targets, prediction, clipped_fraction, before, after, encoder_before, critic_before,
                       encoder_norm, critic_norm)

    def _record_step(self):
        self._step()  # _finish already accumulates this step's diagnostics.


def profile_graph(trainer, output):
    """Kernel counts only; instrumented replay duration is not benchmark timing."""
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as profiler:
        for _ in range(32):
            trainer.graph.replay()
        torch.cuda.synchronize()
    profiler.export_chrome_trace(str(output))
    trace = json.loads(output.read_text())
    kernels = [event for event in trace["traceEvents"] if event.get("cat") == "kernel"]
    return {"replays": 32, "kernel_count": len(kernels),
            "kernels_per_step": len(kernels)/32,
            "summed_kernel_us": sum(event["dur"] for event in kernels),
            "scope": "Same-process CUDA kernel events only; excludes CUDA user annotations and memcpy/memset. Instrumented, not warmed wall timing."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT/"benchmarks/q_sale_v19/fusion")
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument("--candidates", default="sample_finish,cache_sample_finish,autotune_cache_sample_finish")
    parser.add_argument("--profile", action="store_true")
    cli = parser.parse_args()
    if cli.pairs < 2:
        parser.error("use at least two ABBA pairs")
    choices = {"finish": (False, False, True, False), "sample_finish": (False, True, True, False),
               "cache_sample_finish": (True, True, True, False), "sample": (False, True, False, False),
               "autotune_cache_sample_finish": (True, True, True, True)}
    names = cli.candidates.split(",")
    if any(name not in choices for name in names):
        parser.error("unknown candidate")
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    checkpoint = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    _, _, _, _, reference = restore_checkpoint(checkpoint, "cleanrl.ppo_continuous_action_q_sale_pathwise_fisher_v18")
    if checkpoint["implementation_sha256"] != digest(sys.modules[type(reference).__module__].__file__):
        raise ValueError("baseline implementation digest mismatch")
    torch.manual_seed(7001)
    reference.capture()
    initial = snapshot(reference)
    reference.train_rollout()
    report = {"checkpoint": str(cli.checkpoint), "script_sha256": digest(__file__),
              "candidate_sha256": digest(candidate.__file__), "gpu": torch.cuda.get_device_name(),
              "torch": str(torch.__version__), "scope": "Restored1024-SGD whole critic bursts, ABBA, all cache and target refresh costs included; not E2E or aggregate SPS.",
              "candidates": {}}
    if cli.profile:
        cli.output_dir.mkdir(parents=True, exist_ok=True)
        restore(reference, initial)
        report["baseline_kernel_profile"] = profile_graph(reference, cli.output_dir/"baseline_trace.json")
    for name in names:
        cache, fuse_sample, fuse_finish, autotune = choices[name]
        def create(agent, buffer, args, device):
            args.critic_feature_cache, args.critic_graph_block_size = cache, 1
            return FusedCriticTrainer(agent, buffer, args, device,
                                     fuse_sample=fuse_sample, fuse_finish=fuse_finish)
        started = time.perf_counter()
        original_compile = candidate.graph_compile
        if autotune:
            candidate.graph_compile = lambda fn: torch.compile(fn, fullgraph=True, dynamic=False,
                options={"triton.cudagraphs": False, "max_autotune": True,
                         "max_autotune_gemm": True, "max_autotune_gemm_backends": "ATEN,TRITON"})
        try:
            _, _, _, _, trainer = restore_checkpoint(checkpoint, candidate.__name__, create)
        finally:
            candidate.graph_compile = original_compile
        torch.cuda.set_rng_state(initial["rng"])
        trainer.capture()
        state = snapshot(trainer)
        construction_s = time.perf_counter()-started
        restore(reference, initial)
        restore(trainer, state)
        trainer.metrics_accumulator.zero_()
        reference.graph.replay()
        reference_rng = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(state["rng"])
        trainer.graph.replay()
        torch.cuda.synchronize()
        parity = difference(reference, trainer)
        parity["rng_equal"] = bool(torch.equal(reference_rng, torch.cuda.get_rng_state()))
        parity["optimizers"] = optimizer_difference(reference, trainer)
        parity["metrics_max_abs"] = float((reference.metrics-trainer.metrics).abs().max())
        restore(trainer, state)
        trainer.train_rollout()  # Untimed warmup includes every hard-update/cache path.
        rows = []
        for pair in range(cli.pairs):
            for label, arm, saved in (("baseline", reference, initial), ("candidate", trainer, state),
                                       ("candidate", trainer, state), ("baseline", reference, initial)):
                restore(arm, saved)
                rows.append({"pair": pair, "arm": label, **timed_rollout(arm)})
        baseline = [r["wall_s"] for r in rows if r["arm"] == "baseline"]
        optimized = [r["wall_s"] for r in rows if r["arm"] == "candidate"]
        pair_ratios = [np.mean([r["wall_s"] for r in rows if r["pair"] == i and r["arm"] == "baseline"])
                       /np.mean([r["wall_s"] for r in rows if r["pair"] == i and r["arm"] == "candidate"])
                       for i in range(cli.pairs)]
        result = {"construction_capture_s": construction_s, "autotune": autotune,
                  "single_step_parity": parity,
                  "mean_wall_speedup": float(np.mean(baseline)/np.mean(optimized)),
                  "median_wall_speedup": float(np.median(baseline)/np.median(optimized)),
                  "abba_pair_mean_speedups": pair_ratios, "timings": rows}
        if cli.profile:
            restore(trainer, state)
            result["kernel_profile"] = profile_graph(trainer, cli.output_dir/(name+"_trace.json"))
        report["candidates"][name] = result
        print(json.dumps({"candidate": name, **{k: v for k, v in result.items() if k != "timings"}}), flush=True)
        cli.output_dir.mkdir(parents=True, exist_ok=True)
        (cli.output_dir/"fusion.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
        del trainer, state


if __name__ == "__main__":
    main()
