"""Meta-step and executed-write cost of meta_writer v9 (per agent) vs v10 (population), same inputs and shapes.

HalfCheetah shapes (obs 17, act 6), P agents x E envs x T steps, a K-write history, 1000-step episodes at
random phases (so ~2 reader segments per env). Reports per call: wall, host-thread CPU, CUDA kernel count,
GPU busy (union of kernel intervals), peak allocated memory; median over repeats after compile warmup.

    .venv/bin/python -u benchmarks/meta_writer_v10/profile_meta_step.py --version v10 [--agents 16]
"""

import argparse
import importlib.util
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[2]
TOP = 12


def load(version):
    path = ROOT / f"cleanrl/meta_writer/ppo_continuous_action_meta_writer_{version}.py"
    spec = importlib.util.spec_from_file_location(f"meta_writer_{version}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_data(MW, v9, P, E, T, rng, device, chunk, obs_dim=17, act_dim=6):
    n = P * E
    offsets = rng.integers(0, 1000, n)
    step = np.arange(T)[:, None]
    done = (step + offsets[None]) % 1000 == 999
    g = torch.Generator(device=device).manual_seed(int(rng.integers(1 << 30)))
    randn = lambda *s: torch.randn(*s, device=device, generator=g)  # noqa: E731
    data = {"obs": randn(n, T, obs_dim), "native": torch.rand(n, T, act_dim, device=device, generator=g) * 0.98 + 0.01,
            "reward": randn(n, T), "rtg": randn(n, T), "adv": randn(n, T), "outer_adv": randn(n, T),
            "start": torch.as_tensor(np.vstack((np.ones((1, n)), done[:-1])).T, device=device).float(),
            "end": torch.as_tensor(done.T, device=device).float(), "age": torch.rand(n, T, device=device),
            "remaining": torch.rand(n, T, device=device), "lifetime_age": torch.rand(P, device=device)}
    if v9:
        data["agent_segments"] = [MW.packed_segments(done[:, k * E:(k + 1) * E], device) for k in range(P)]
    else:
        data["segments"] = MW.chunk_segments(done, P, chunk, device)
    return data


def measure(fn, repeats, warmup):
    walls, cpus = [], []
    for index in range(warmup + repeats):
        torch.cuda.synchronize()
        wall, cpu = time.perf_counter(), time.thread_time()
        fn()
        cpu = time.thread_time() - cpu
        torch.cuda.synchronize()
        if index >= warmup:
            walls.append(time.perf_counter() - wall)
            cpus.append(cpu)
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    kernels = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    spans = sorted((e.time_range.start, e.time_range.end) for e in kernels)
    busy, end = 0.0, -1.0
    for a, b in spans:
        if b > end:
            busy += b - max(a, end)
            end = b
    totals = {}
    for e in kernels:
        count, total = totals.get(e.name, (0, 0.0))
        totals[e.name] = (count + 1, total + e.time_range.end - e.time_range.start)
    top = sorted(totals.items(), key=lambda item: -item[1][1])[:TOP]
    return {"wall_s": statistics.median(walls), "cpu_s": statistics.median(cpus), "kernels": len(kernels),
            "gpu_busy_s": busy / 1e6, "peak_gib": peak,
            "top_kernels": [(name[:90], count, round(total / 1e3, 2)) for name, (count, total) in top]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", default="v10")
    parser.add_argument("--agents", type=int, default=16)
    parser.add_argument("--envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1024)
    parser.add_argument("--unroll", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--chunk", type=int, default=4, help="v10 agent_chunk")
    parser.add_argument("--checkpoint-unroll", action="store_true")
    parser.add_argument("--cprofile", action="store_true", help="host-side Python profile of one meta-step")
    cli = parser.parse_args()
    MW = load(cli.version)
    v9 = cli.version == "v9"
    MW.configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    device = torch.device("cuda")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    P, E, T = cli.agents, cli.envs, cli.steps
    extra = {} if v9 else {"agent_chunk": cli.chunk}
    args = MW.Args(num_agents=P, num_envs=E, num_steps=T, unroll=cli.unroll, **extra)
    layout = MW.Layout(17, 12, 43)
    meta = MW.MetaWriter(layout, args, torch.zeros(6, device=device)).to(device)
    if not cli.no_compile:
        if v9:
            meta.actor = torch.compile(MW.actor_forward, dynamic=False)
            meta.backward_pass = torch.compile(meta.backward_pass, dynamic=False)
            meta.rows = torch.compile(meta.rows, dynamic=False)
        else:
            MW.compile_meta(meta)
    generator = torch.Generator(device=device).manual_seed(0)
    state = MW.initial_state(layout, args, device, list(range(P)))
    datas = [make_data(MW, v9, P, E, T, rng, device, cli.chunk) for _ in range(cli.unroll + 1)]
    noises = [meta.draw_noise(P, generator) for _ in datas]

    def write(state, noise, data):
        with torch.no_grad():
            if v9:
                rule = {name: p.detach().clone() for name, p in meta.named_parameters()}
                outputs = [MW.execute_write(meta, rule, MW.agent_rows(state, k), MW.agent_rows(noise, k),
                                            MW.agent_data(data, k, E)) for k in range(P)]
                return {name: torch.cat([new[name] for new, _ in outputs]) for name in state}, rule
            rule = meta.flat_rule()
            return MW.execute_write(meta, rule, state, noise, data)[0], rule

    entries = []
    for noise, data in zip(noises[:-1], datas[:-1]):
        new, rule = write(state, noise, data)
        entries.append(MW.Write(state, noise, data, rule, np.ones(P, dtype=bool)))
        state = new
    now = datas[-1]
    with torch.no_grad():
        now["exec_logp"] = meta.logp(meta.sample(state, noises[-1]), now)
    odd = torch.arange(P, device=device) % 2 == 1

    def meta_step():
        if v9:
            results = [MW.agent_meta_gradient(meta, entries, k, noises[-1], now, E, cli.checkpoint_unroll)
                       for k in range(P)]
            errors = torch.stack([r[1] for r in results])
            flats = torch.stack([r[2] for r in results])
        else:
            _, _, errors, flats = MW.population_meta_gradient(meta, entries, noises[-1], now, cli.checkpoint_unroll)
        MW.combine_agent_gradients(flats, errors <= args.recompute_tolerance, odd)
        return errors

    report = {"version": cli.version, "agents": P, "envs": E, "steps": T, "unroll": cli.unroll,
              "compile": not cli.no_compile, "chunk": None if v9 else meta.agent_chunk,
              "checkpoint_unroll": cli.checkpoint_unroll,
              "recompute_error_max": float(meta_step().max()),
              "meta_step": measure(meta_step, cli.repeats, cli.warmup),
              "write": measure(lambda: write(entries[-1].previous, noises[-2], datas[-2]), cli.repeats, cli.warmup)}
    print(json.dumps(report))
    if cli.cprofile:
        import cProfile
        import pstats
        profiler = cProfile.Profile()
        profiler.enable()
        meta_step()
        torch.cuda.synchronize()
        profiler.disable()
        pstats.Stats(profiler).sort_stats("tottime").print_stats(25)


if __name__ == "__main__":
    main()
