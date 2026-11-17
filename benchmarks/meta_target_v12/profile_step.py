"""Where the GPU time of one v12 inner step / recompute segment goes: eager vs CUDA-graph wall time (CUDA events,
median of repeats) and the eager profile's top kernels (kernel-bound vs launch-bound).

    .venv/bin/python benchmarks/meta_target_v12/profile_step.py --students 4
"""
import argparse
import functools
import json
import statistics

import torch
from torch.profiler import ProfilerActivity, profile

from memory_probe import load, make_batch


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
    parser.add_argument("--students", type=int, default=4)
    parser.add_argument("--cg", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--top", type=int, default=12)
    parser.add_argument("--obs-dim", type=int, default=17)
    options = parser.parse_args()
    module = load()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    args = module.validate_args(module.Args(num_students=options.students, student_cg_iterations=options.cg,
                                            compile=False))
    population = module.Population(args, options.obs_dim, 6, torch.zeros(6, device="cuda"), torch.device("cuda"))
    meta = module.MetaTarget(args.meta_hidden, args.lifetime_hidden, 1.0, args.head_init_std, args.prediction_dim,
                             args.evidence_odd).cuda()
    batch = make_batch(module, population, torch.Generator(device="cuda").manual_seed(0), options.obs_dim)
    mask = torch.ones(options.students, device="cuda")
    progress = torch.full((options.students,), 0.3, device="cuda")
    step_args = (population.actor, population.memory, batch, mask, progress)
    seg_args = (*step_args, {n: torch.randn_like(p) for n, p in population.actor.items()},
                torch.zeros_like(population.memory), torch.tensor(1e-3, device="cuda"), mask)

    def step(*a):
        with torch.no_grad():
            return module.inner_step(population, meta, *a)

    segment = functools.partial(module.segment_vjp, population, meta)
    results = {"eager_step_s": timed(lambda: step(*step_args), options.repeats),
               "eager_segment_s": timed(lambda: segment(*seg_args), options.repeats)}
    step_graph = module.CapturedCall(step, *step_args)
    segment_graph = module.CapturedCall(segment, *seg_args)
    results["graph_step_s"] = timed(lambda: step_graph(*step_args), options.repeats)
    results["graph_segment_s"] = timed(lambda: segment_graph(*seg_args), options.repeats)
    print(json.dumps({"options": vars(options), **results}))
    if not options.top:
        return
    for name, fn in (("step", lambda: step(*step_args)), ("segment", lambda: segment(*seg_args))):
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            fn()
            torch.cuda.synchronize()
        events = prof.key_averages()
        total = sum(e.device_time_total for e in events) / 1e6
        print(f"== {name}: summed kernel time {total:.4f} s, kernels {sum(e.count for e in events)}")
        print(events.table(sort_by="device_time_total", row_limit=options.top, max_name_column_width=70))


if __name__ == "__main__":
    main()
