"""Cost of the stacked learner for K arms on 100k lived rows: updates per second, kernels and kernel time per update, memory.

usage (repo root, through mlq): python benchmarks/td7_fast/measure_stack.py [--arms 1 2 4 8 16] [--play] [--profile 8] [--capacity 501000]
"""

import argparse
import json
import subprocess
import sys
import time

import torch

sys.path.insert(0, ".")
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from cleanrl.shared.td7_stack import NETS, LearnerArm, StackedTD7  # noqa: E402
from cleanrl.td7.selves import td7_practice_value_v11 as single  # noqa: E402

FORK = "/var/tmp/infogain/own/fork.pt"


def fresh(seed):
    """The seven networks as the single trainer initializes them for this seed."""
    torch.manual_seed(seed)
    nets = {}
    for net in ("actor", "actor_target", "critic", "critic_target", "encoder", "fixed_encoder", "fixed_encoder_target"):
        make = {"actor": lambda: single.Actor(25, 6, 18, state_dependent=True), "critic": lambda: single.TwinCritic(25, 6, 18)}
        nets[net] = make.get(net.replace("_target", ""), lambda: single.Encoder(25, 6))().state_dict()
    nets |= {"actor_target": nets["actor"], "critic_target": nets["critic"], "fixed_encoder": nets["encoder"], "fixed_encoder_target": nets["encoder"]}
    assert set(nets) == set(NETS)
    return nets


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arms", type=int, nargs="*", default=[1, 2, 4, 8, 16])
    p.add_argument("--play", action="store_true")
    p.add_argument("--profile", type=int, default=0)
    p.add_argument("--capacity", type=int, default=501000)
    p.add_argument("--seconds", type=float, default=5)
    p.add_argument("--options", type=json.loads, default={})
    a = p.parse_args()
    if len(a.arms) > 1:  # a process each: compiled updates of other sizes count towards torch's recompile limit
        for K in a.arms:
            given = [x for x in sys.argv[1:]]
            at = given.index("--arms") + 1 if "--arms" in given else None
            if at:
                while at < len(given) and not given[at].startswith("--"):
                    given.pop(at)
                given.pop(at - 1)
            subprocess.run([sys.executable, "-u", __file__, *given, "--arms", str(K)], check=True)
        return
    configure_runtime()
    fork = torch.load(FORK, map_location="cpu", weights_only=False)
    print("load:", open("/proc/loadavg").read().strip(), "| GPU processes:",
          subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip().replace("\n", " ; "), flush=True)
    for K in a.arms:
        arms = [LearnerArm(seed=1 + k, play=a.play, mean_target=a.play, target_update_rate=50 if a.play else 250) for k in range(K)]
        began = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        g = StackedTD7(arms, [fresh(1 + k) for k in range(K)], 25, 6, 18, a.capacity, 1000, compile_options=a.options)
        for i in range(0, 100000, 1000):
            g.staging[:] = fork["storage"][i : i + 1000]
            g.size = [i + 1000] * K
            g.rows[:, i : i + 1000] = g.staging.cuda()
        g.leaf[:, :100000] = 1.0
        g._replant()
        g.S["change_scale"][:] = fork["scalars"]["change_scale"].cuda()
        g.train([500] * K)
        torch.cuda.synchronize()
        built = time.perf_counter() - began
        began, updates, issued = time.perf_counter(), 0, 0.0
        while time.perf_counter() - began < a.seconds:
            t = time.perf_counter()
            g.train([500] * K)
            issued += time.perf_counter() - t
            torch.cuda.synchronize()
            updates += 500
        rate = updates / (time.perf_counter() - began)
        out = dict(K=K, stacked_updates_per_s=round(rate), arm_updates_per_s=round(K * rate), us_per_update=round(1e6 / rate), issue_share=round(issued * rate / updates, 2),
                   peak_mb=round(torch.cuda.max_memory_allocated() / 2**20), built_s=round(built, 1), critic_loss=round(g.S["metrics"][0, 1].item(), 3))
        if K == a.profile:
            from torch.profiler import ProfilerActivity, profile

            with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
                t = time.perf_counter()
                g.train([100] * K)
                torch.cuda.synchronize()
                wall = time.perf_counter() - t
            path = f"/var/tmp/td7_fast/stack_{K}.json"
            prof.export_chrome_trace(path)
            events = [e for e in json.load(open(path))["traceEvents"] if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
            by = {}
            for e in events:
                row = by.setdefault(e["name"][:110], [0, 0.0])
                row[0] += 1
                row[1] += e["dur"]
            out |= dict(profiled_wall_us=round(1e4 * wall), kernels=len(events) / 100, kernel_us=round(sum(e["dur"] for e in events) / 100, 1))
        print(json.dumps(out), flush=True)
        if K == a.profile:
            for name, (count, us) in sorted(by.items(), key=lambda x: -x[1][1])[:45]:
                print(f"   {us / 100:8.1f} us  x{count / 100:6.2f}  {name}", flush=True)
        del g
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
