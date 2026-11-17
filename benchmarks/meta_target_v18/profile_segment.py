"""Where the GPU time of one meta_target inner step / recompute segment goes, at the training shape
(K = 8 students x 8 envs x 256 steps, HalfCheetah dims). CUDA-graph replay time (CUDA events, median of repeats), the
eager profile's kernel count and summed kernel time (launch-bound vs kernel-bound), the top kernels, and peak memory.
A benchmark, not a training run.

    .venv/bin/python benchmarks/meta_target_v18/profile_segment.py --script cleanrl/meta_target/ppo_continuous_action_meta_target_v17.py
"""
import argparse
import functools
import importlib.util
import json
import statistics
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[2]
OBS, DIMS = 17, 6


def load(script):
    spec = importlib.util.spec_from_file_location(Path(script).stem, ROOT / script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_batch(module, population, generator):
    K, E, T = population.K, population.E, population.T
    kw = {"device": "cuda", "generator": generator}
    obs, tail = torch.randn(K, T * E, OBS, **kw), torch.randn(K, E, OBS, **kw)
    with torch.no_grad():
        logits, _ = population.policy(population.actor, obs)
        alpha, beta = module.beta_parameters(logits)
        native = torch.distributions.Beta(alpha, beta).sample() * 0.98 + 0.01
        old_native = module.beta_log_prob(alpha, beta, native)
    term = (torch.rand(T, K, E, **kw) < 0.01).float()
    trunc = torch.zeros_like(term)
    values = torch.randn(T, K, E, **kw)
    teacher = {"logits": module.to_time(logits, T, E), "native": module.to_time(native, T, E),
               "advantages": torch.randn(T, K, E, **kw), "deltas": torch.randn(T, K, E, **kw), "values": values,
               "next_values": values + 0.1 * torch.randn(T, K, E, **kw), "rewards": torch.randn(T, K, E, **kw),
               "terminations": term, "truncations": trunc, "dim_logp": module.to_time(old_native, T, E)}
    return {"obs": obs, "tail": tail, "native": native, "done": torch.maximum(term, trunc), "teacher": teacher}


def timed(fn, repeats):
    times = []
    for _ in range(repeats):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        stop.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(stop) / 1e3)
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", default="cleanrl/meta_target/ppo_continuous_action_meta_target_v17.py")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--top", type=int, default=15)
    parser.add_argument("--extra", nargs="*", default=[], help="Args overrides as key=value (python literals)")
    parser.add_argument("--no-checkpoint", action="store_true",
                        help="replace torch.utils.checkpoint in the script by a plain call (keep every graph)")
    parser.add_argument("--shapes", type=int, default=0, help="print the top matmuls by input shape")
    parser.add_argument("--keep-teacher-graph", action="store_true",
                        help="call the teacher without checkpointing (the CG iterations stay checkpointed)")
    options = parser.parse_args()
    module = load(options.script)
    if options.no_checkpoint:
        module.checkpoint = lambda fn, *a, **_: fn(*a)
    elif options.keep_teacher_graph:
        original = module.checkpoint
        module.checkpoint = lambda fn, *a, **k: fn(*a) if isinstance(fn, torch.nn.Module) else original(fn, *a, **k)
    module.configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(0)
    overrides = {k: eval(v) for k, v in (item.split("=", 1) for item in options.extra)}
    args = module.validate_args(module.Args(**{"compile": False, **overrides}))
    population = module.Population(args, OBS, DIMS, torch.zeros(DIMS, device="cuda"), torch.device("cuda"))
    meta = module.MetaTarget(args.meta_hidden, args.lifetime_hidden, args.output_scale, args.head_init_std,
                             args.prediction_dim, args.evidence_odd).cuda()
    batch = make_batch(module, population, torch.Generator(device="cuda").manual_seed(0))
    K = args.num_students
    mask = torch.ones(K, device="cuda")
    progress = torch.full((K,), 0.3, device="cuda")
    step_args = (population.actor, population.memory, batch, mask, progress)
    seg_args = (*step_args, {n: torch.randn_like(p) for n, p in population.actor.items()},
                torch.zeros_like(population.memory), torch.tensor(1e-3, device="cuda"), mask)

    def step(*a):
        with torch.no_grad():
            return module.inner_step(population, meta, *a)

    segment = functools.partial(module.segment_vjp, population, meta)
    torch.cuda.reset_peak_memory_stats()
    step_graph = module.CapturedCall(step, *step_args)
    segment_graph = module.CapturedCall(segment, *seg_args)
    results = {"script": options.script, "overrides": overrides, "no_checkpoint": options.no_checkpoint, "keep_teacher_graph": options.keep_teacher_graph,
               "graph_step_s": timed(lambda: step_graph(*step_args), options.repeats),
               "graph_segment_s": timed(lambda: segment_graph(*seg_args), options.repeats),
               "eager_segment_s": timed(lambda: segment(*seg_args), 3),
               "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
               "reserved_gib": torch.cuda.memory_reserved() / 2**30}
    for name, fn in (("step", lambda: step(*step_args)), ("segment", lambda: segment(*seg_args))):
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        events = prof.key_averages()
        results[f"{name}_kernel_s"] = sum(e.device_time_total for e in events) / 1e6
        results[f"{name}_kernels"] = sum(e.count for e in events)
        if options.top and name == "segment":
            print(events.table(sort_by="device_time_total", row_limit=options.top, max_name_column_width=60))
    if options.shapes:  # which matmuls: aten ops by input shape, device time
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            segment(*seg_args)
            torch.cuda.synchronize()
        rows = [e for e in prof.key_averages(group_by_input_shape=True)
                if e.key in ("aten::mm", "aten::bmm", "aten::addmm", "aten::baddbmm", "aten::matmul")]
        rows.sort(key=lambda e: -e.device_time_total)
        for e in rows[:options.shapes]:
            print(f"{e.key:12s} calls {e.count:5d} device {e.device_time_total / 1e3:8.2f} ms  {e.input_shapes}")
    print(json.dumps(results))


if __name__ == "__main__":
    main()
