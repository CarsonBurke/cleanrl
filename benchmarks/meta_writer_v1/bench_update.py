"""Cost of one meta-writer iteration's learner work at full scale, without environments.

Times the K-step replayed meta-update (forward + backward + Adam) and the executed write, and
reports peak allocated memory, on synthetic rollouts of the real shapes. Usage:
    python benchmarks/meta_writer_v1/bench_update.py [--unroll 4] [--no-checkpoint] [--no-compile]
"""
import argparse
import importlib.util
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "meta_writer_v1", ROOT / "cleanrl/meta_writer/ppo_continuous_action_meta_writer_v1.py")
MW = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MW)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--unroll", type=int, default=4)
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--iterations", type=int, default=8)
    cli = parser.parse_args()
    MW.configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    args = MW.Args(unroll=cli.unroll)
    A, E, T = args.num_agents, args.num_envs, args.num_steps
    N = A * E
    layout = MW.Layout(17, 12, 43)
    state = MW.initial_state(layout, args, "cuda")
    meta = MW.MetaWriter(layout, args, torch.zeros(6, device="cuda")).cuda()
    optimizer = torch.optim.Adam(meta.parameters(), lr=args.meta_learning_rate, fused=True)
    if not cli.no_compile:
        meta.actor = torch.compile(MW.actor_forward, dynamic=False)
        meta.backward_pass = torch.compile(meta.backward_pass, dynamic=False)
        meta.rows = torch.compile(meta.rows, dynamic=False)
    generator = torch.Generator(device="cuda").manual_seed(0)
    rng = np.random.default_rng(0)

    def rollout():
        done = rng.random((T, N)) < 1e-3
        data = {"obs": torch.randn(N, T, 17, device="cuda"),
                "native": torch.rand(N, T, 6, device="cuda") * 0.98 + 0.01,
                "reward": torch.randn(N, T, device="cuda"), "rtg": torch.randn(N, T, device="cuda"),
                "adv": torch.randn(N, T, device="cuda"), "start": torch.zeros(N, T, device="cuda"),
                "end": torch.as_tensor(done.T, device="cuda").float(), "age": torch.rand(N, T, device="cuda"),
                "remaining": torch.rand(N, T, device="cuda"), "progress": torch.tensor(0.5, device="cuda"),
                "segments": MW.packed_segments(done, "cuda")}
        return data

    def replay(start, noise_now, data_now, noise_next, data_next):
        new, _ = meta.step(start, meta.sample(start, noise_now), data_now)
        logratio = meta.logp(meta.sample(new, noise_next), data_next) - data_next["exec_logp"]
        return new, -(data_next["adv"] * logratio.exp()).mean()

    history = []
    for _ in range(cli.unroll + 1):
        noise, data = meta.draw_noise(A, generator), rollout()
        with torch.no_grad():
            data["exec_logp"] = meta.logp(meta.sample(state, noise), data)
        history.append((state, noise, data))

    timings = []
    for iteration in range(cli.iterations):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        replayed, loss = history[0][0], 0.0
        for (_, n0, d0), (_, n1, d1) in zip(history, history[1:]):
            if cli.no_checkpoint:
                replayed, step_loss = replay(replayed, n0, d0, n1, d1)
            else:
                replayed, step_loss = checkpoint(replay, replayed, n0, d0, n1, d1, use_reentrant=False)
            loss = loss + step_loss
        optimizer.zero_grad(set_to_none=True)
        (loss / cli.unroll).backward()
        torch.nn.utils.clip_grad_norm_(meta.parameters(), 1.0, foreach=True)
        optimizer.step()
        torch.cuda.synchronize()
        middle = time.perf_counter()
        with torch.no_grad():
            meta.step(history[-1][0], meta.sample(history[-1][0], history[-1][1]), history[-1][2])
        torch.cuda.synchronize()
        end = time.perf_counter()
        peak = torch.cuda.max_memory_allocated() / 2**30
        timings.append((middle - start, end - middle))
        print(f"iter {iteration}: meta-update {1e3 * (middle - start):.0f} ms, "
              f"executed write {1e3 * (end - middle):.0f} ms, peak {peak:.2f} GiB", flush=True)
    steady = np.array(timings[2:])
    print(f"steady: meta-update {1e3 * steady[:, 0].mean():.0f} ms, write {1e3 * steady[:, 1].mean():.0f} ms "
          f"(unroll {cli.unroll}, checkpoint {not cli.no_checkpoint}, compile {not cli.no_compile})")


if __name__ == "__main__":
    main()
