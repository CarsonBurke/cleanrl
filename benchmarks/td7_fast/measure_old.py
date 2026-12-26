"""Cost of the present trainer (td7_practice_control_v2 / td7_practice_value_v11): alone, and N processes side by side.

usage (repo root, through mlq with --max-parallel-runs 1): python benchmarks/td7_fast/measure_old.py [--procs 1 2 4 8] [--trainer control_v2] [--mps] [--profile]
Each child builds the trainer's own agent, fills the replay with 100k lived rows (/var/tmp/infogain/own/fork.pt), waits for the others,
then runs the trainer's own bursts for a fixed time. Acting, physics and evaluation are timed in the same process afterwards.
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import time

FORK = "/var/tmp/infogain/own/fork.pt"
TRAINERS = {"control_v2": "td7_practice_control_v2", "value_v11": "td7_practice_value_v11"}


def child(trainer, seconds, profile):
    sys.path.insert(0, ".")
    import gymnasium as gym
    import numpy as np
    import torch

    spec = importlib.util.spec_from_file_location("old", f"cleanrl/td7/selves/{TRAINERS[trainer]}.py")
    T = importlib.util.module_from_spec(spec)
    sys.modules["old"] = T
    spec.loader.exec_module(T)

    class Log:
        def add_scalar(self, *a):
            pass

    torch.manual_seed(1)
    T.configure_runtime()
    g = T.TD7Agent(25, 6, 17, 1000, T.Args(), torch.device("cuda"), Log())
    rows = torch.load(FORK, map_location="cpu", weights_only=False)["storage"].numpy()
    for i in range(0, 100000, 1000):
        g.staging_np[:1000] = rows[i : i + 1000]
        g.staged = 1000
        g.flush()
    g.train_burst(500)
    torch.cuda.synchronize()
    print("ready", flush=True)
    sys.stdin.readline()
    began, updates = time.perf_counter(), 0
    issued = 0.0
    while time.perf_counter() - began < seconds:
        t = time.perf_counter()
        for _ in range(500):
            g.train()
        issued += time.perf_counter() - t
        g.policy.refresh()
        updates += 500
    out = dict(updates_per_s=updates / (time.perf_counter() - began), issue_share=issued / (time.perf_counter() - began))
    out["torch_peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
    env = gym.make("HalfCheetah-v4")
    raw, _ = env.reset(seed=1)
    breaks, sense, rng = T.Breaks(env), T.make_sense(range(8)), np.random.default_rng(1)
    breaks.reset()
    want = np.eye(18, dtype=np.float32)[0]
    spent = np.zeros(3)
    for _ in range(1000):
        t0 = time.perf_counter()
        a = g.select_action(sense(raw), want, rng)
        t1 = time.perf_counter()
        raw, *_ = env.step(a)
        t2 = time.perf_counter()
        breaks.step(a)
        spent += t1 - t0, t2 - t1, time.perf_counter() - t2
    out |= dict(zip(("act_us", "env_us", "breaks_us"), (spent * 1000).round(1).tolist()))
    if profile:
        from torch.profiler import ProfilerActivity, profile as prof

        torch.cuda.synchronize()
        n = 200
        with prof(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as p:
            t = time.perf_counter()
            for _ in range(n):
                g.train()
            torch.cuda.synchronize()
            wall = time.perf_counter() - t
        path = f"/var/tmp/td7_fast/old_{trainer}.json"
        p.export_chrome_trace(path)
        events = [e for e in json.load(open(path))["traceEvents"] if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
        by = {}
        for e in events:
            row = by.setdefault(e["name"][:70], [0, 0.0])
            row[0] += 1
            row[1] += e["dur"]
        out |= dict(profiled_wall_us=1e6 * wall / n, kernels_per_update=len(events) / n, kernel_us_per_update=sum(e["dur"] for e in events) / n)
        out["top"] = [(k, round(c / n, 2), round(d / n, 1)) for k, (c, d) in sorted(by.items(), key=lambda x: -x[1][1])[:25]]
    print(json.dumps(out), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--procs", type=int, nargs="*", default=[1, 2, 4, 8])
    p.add_argument("--trainer", default="control_v2")
    p.add_argument("--seconds", type=float, default=8)
    p.add_argument("--mps", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--child", action="store_true")
    a = p.parse_args()
    if a.child:
        return child(a.trainer, a.seconds, a.profile)
    env = dict(os.environ)
    if a.mps:  # a private server: only these children are its clients
        for name, folder in (("CUDA_MPS_PIPE_DIRECTORY", "pipe"), ("CUDA_MPS_LOG_DIRECTORY", "log")):
            env[name] = f"/var/tmp/td7_fast/mps_{folder}"
            os.makedirs(env[name], exist_ok=True)
        subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, check=True)
    print("load:", open("/proc/loadavg").read().strip(), "| cpus", len(os.sched_getaffinity(0)), flush=True)
    apps = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], capture_output=True, text=True).stdout
    print("other processes on the GPU:", apps.strip().replace("\n", " ; ") or "none", flush=True)
    try:
        for n in a.procs:
            command = [sys.executable, "-u", __file__, "--child", "--trainer", a.trainer, "--seconds", str(a.seconds)]
            if a.profile and n == 1:
                command.append("--profile")
            kids = [subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) for _ in range(n)]
            for kid in kids:
                line = kid.stdout.readline()
                assert line.strip() == "ready", line
            for kid in kids:
                kid.stdin.write("go\n")
                kid.stdin.flush()
            time.sleep(a.seconds / 2)
            smi = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
            outs = [json.loads(kid.communicate()[0].splitlines()[-1]) for kid in kids]
            rates = [round(o["updates_per_s"]) for o in outs]
            print(json.dumps({"mps": a.mps, "procs": n, "aggregate_updates_per_s": sum(rates), "each": rates, "gpu": smi, **{k: v for k, v in outs[0].items() if k != "top"}}), flush=True)
            for row in outs[0].get("top", []):
                print("   ", *row, sep="  ", flush=True)
    finally:
        if a.mps:
            subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=env)


if __name__ == "__main__":
    main()
