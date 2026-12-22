"""Phase profiler for qsd_fast_ens trainers: wraps hot methods with CUDA-synchronized timers.

Usage (through mlq): .venv/bin/python -u scripts/profile_qsd_phases.py --module <module> --skip 4 -- <trainer args>
Prints per-iteration mean wall time of each wrapped method (inclusive) and call counts, after `--skip`
iterations (compile/capture warmup). Sync wrappers serialize the stream, so totals are upper bounds on
overlap-free cost; their ratios attribute the update.
"""
import argparse
import collections
import functools
import importlib
import sys
import time

import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

p = argparse.ArgumentParser()
p.add_argument("--module", default="cleanrl.ppo_continuous_action_qsd_fast_ens_v7")
p.add_argument("--skip", type=int, default=4)
p.add_argument("--torch-profile", type=int, default=0, help="also run torch.profiler over this many iterations")
ns, rest = p.parse_known_args()
if rest and rest[0] == "--":
    rest = rest[1:]
mod = importlib.import_module(ns.module)

stats = collections.defaultdict(lambda: [0.0, 0])
depth = [0]
state = {"iter": 0}


def wrap(cls, name, label=None):
    fn = getattr(cls, name)
    label = label or f"{cls.__name__}.{name}"

    @functools.wraps(fn)
    def inner(*a, **k):
        if state["iter"] <= ns.skip:
            return fn(*a, **k)
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn(*a, **k)
        torch.cuda.synchronize()
        s = stats[label]
        s[0] += time.perf_counter() - t
        s[1] += 1
        return out

    setattr(cls, name, inner)


A, Cr, T = mod.FastEnsActorV1, mod.FastEnsCriticV1, mod.HindsightTrust
for name in ["train_rollout", "_train_rows", "_compute_actor_gradient", "solve", "_candidate_kl", "_current_kl",
             "expected_q_gain", "_distill_switch", "state_terms", "load_rollout", "_load_basis", "_set_candidate",
             "_kl_descent", "predicted_head_gains", "paired_gains", "draw_values"]:
    if hasattr(A, name):
        wrap(A, name)
for name in ["train_segment", "refresh_feature_cache", "_run_joint_steps", "hard_update"]:
    if hasattr(Cr, name):
        wrap(Cr, name)
for name in ["update", "record"]:
    wrap(T, name)
for extra in ["fast_diagnostic_values_ens"]:
    if hasattr(mod, extra):
        f = getattr(mod, extra)

        def mk(f=f, extra=extra):
            @functools.wraps(f)
            def g(*a, **k):
                if state["iter"] <= ns.skip:
                    return f(*a, **k)
                torch.cuda.synchronize(); t = time.perf_counter()
                o = f(*a, **k)
                torch.cuda.synchronize(); s = stats[extra]; s[0] += time.perf_counter() - t; s[1] += 1
                return o
            return g
        setattr(mod, extra, mk())

# count iterations via the writer's SPS scalar (one per iteration)
from torch.utils.tensorboard import SummaryWriter
orig_add = SummaryWriter.add_scalar
iter_t = [None]
prof = [None]


def add_scalar(self, tag, value, step=None, *a, **k):
    if tag == "charts/SPS":
        torch.cuda.synchronize()
        now = time.perf_counter()
        if state["iter"] > ns.skip and iter_t[0] is not None:
            stats["~iteration_wall"][0] += now - iter_t[0]
            stats["~iteration_wall"][1] += 1
        iter_t[0] = now
        state["iter"] += 1
        if ns.torch_profile and state["iter"] == ns.skip + 1:
            prof[0] = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            prof[0].__enter__()
        if prof[0] is not None and state["iter"] == ns.skip + 1 + ns.torch_profile:
            prof[0].__exit__(None, None, None)
            print(prof[0].key_averages().table(sort_by="cuda_time_total", row_limit=40), flush=True)
            prof[0] = None
        if state["iter"] > ns.skip:
            report()
    return orig_add(self, tag, value, step, *a, **k)


SummaryWriter.add_scalar = add_scalar


def report():
    n = max(1, stats["~iteration_wall"][1])
    lines = [f"[profile] iters={n}"]
    for k, (tot, cnt) in sorted(stats.items(), key=lambda kv: -kv[1][0]):
        lines.append(f"[profile] {k:45s} {1000*tot/n:9.1f} ms/iter  calls/iter={cnt/n:6.2f}")
    print("\n".join(lines), flush=True)


sys.argv = [mod.__file__] + rest
mod.main()
