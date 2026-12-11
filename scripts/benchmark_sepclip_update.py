"""Time one PPO update step of the SepClip control trainer under different executions.

Each mode builds the same seeded Agent and data and runs the full trainer update
(loss forward, backward, two per-network grad clips, fused Adam, nGPT matrix
renormalization). Run ONE mode per process: building several cudagraph-compiled
models in one process has segfaulted on ROCm.

  trainer : exactly the frozen trainer (reduce-overhead loss, eager clip/Adam,
            Inductor normalize_matrices)
  graph   : cleanrl.shared.cuda_update.CudaGraphUpdate (whole step in one graph)
  fused   : graph, with the loss forward+backward as fused Triton kernels
  --chunks N switches the Agent to N-way split-K weight gradients (fast_v1 only).

Prints GPU ms/update, host CPU ms/update (exposes spin-waiting), and a SHA-256 of
all parameters after --check-steps updates so modes can be compared bit for bit.
"""
import argparse
import hashlib
import importlib
import time
import types

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.cuda_update import CudaGraphUpdate
from cleanrl.shared.fused_sepclip_update import FusedSepClipLoss


def build(module, mode, batch, device, chunks, block=32, warps=4):
    args = module.Args()
    args.num_envs, args.num_steps, args.num_minibatches = 16, batch // 16, 1
    args = module.validate_args(args)
    torch.manual_seed(1)
    envs = types.SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, (6,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float32))
    agent = (module.Agent(envs, chunks) if chunks else module.Agent(envs)).to(device)
    agent.normalize_matrices()
    gen = torch.Generator(device=device).manual_seed(0)
    data = (torch.randn(batch, 17, device=device, generator=gen),
            torch.rand(batch, 6, device=device, generator=gen).clamp(1e-3, 1 - 1e-3),
            torch.randn(batch, device=device, generator=gen) - 3,
            torch.randn(batch, device=device, generator=gen),
            torch.randn(batch, device=device, generator=gen),
            torch.randn(batch, device=device, generator=gen))
    shuffle = torch.Generator(device=device).manual_seed(1)
    actor_params, critic_params = tuple(agent.actor.parameters()), tuple(agent.critic.parameters())

    def loss_fn(*tensors):
        return module.ppo_loss(agent, *tensors, args)

    if mode == "trainer":
        optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
        loss_model = torch.compile(loss_fn, mode="reduce-overhead", fullgraph=True, dynamic=False)
        normalize = torch.compile(agent.normalize_matrices, fullgraph=True,
                                  options={"triton.cudagraphs": False})
        grad_norms = torch.empty(2, device=device)
        metrics_out = torch.empty(6, device=device)

        def step(lr):
            optimizer.param_groups[0]["lr"] = lr
            indices = torch.randperm(batch, device=device, generator=shuffle)
            torch.compiler.cudagraph_mark_step_begin()
            loss, metrics = loss_model(*(t[indices] for t in data))
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norms[0] = nn.utils.clip_grad_norm_(actor_params, 0.5, foreach=True)
            grad_norms[1] = nn.utils.clip_grad_norm_(critic_params, 0.5, foreach=True)
            optimizer.step()
            normalize()
            metrics_out.copy_(metrics)
    else:
        optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)

        if mode == "fused":
            fused = FusedSepClipLoss(agent, clip_coef=args.clip_coef, clip_coef_upper=args.clip_coef_upper,
                                     vf_coef=args.vf_coef, norm_adv=args.norm_adv, clip_vloss=args.clip_vloss,
                                     block=block, num_warps=warps)

            def minibatch_loss(indices):
                return fused(*data, indices)
        else:
            compiled_loss = graph_compile(loss_fn)

            def minibatch_loss(indices):
                return compiled_loss(*(t[indices] for t in data))

        update = CudaGraphUpdate(
            minibatch_loss, optimizer, (torch.arange(batch, device=device),), modules=(agent,),
            max_grad_norm=0.5, clip_groups=(actor_params, critic_params),
            post_step=graph_compile(agent.normalize_matrices), compile_loss=False,
        )

        def step(lr):
            update.set_learning_rate(lr)
            update(torch.randperm(batch, device=device, generator=shuffle))
    return agent, step, args


def param_digest(agent):
    flat = torch.cat([p.detach().reshape(-1) for p in agent.parameters()]).cpu().numpy()
    return hashlib.sha256(flat.tobytes()).hexdigest()[:16]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", default="cleanrl.ppo_continuous_action_sepclip_fast_v1")
    parser.add_argument("--chunks", type=int, default=0, help="split-K row blocks (0 = BLAS)")
    parser.add_argument("--block", type=int, default=32, help="fused rows per program")
    parser.add_argument("--warps", type=int, default=4, help="fused warps per program")
    parser.add_argument("--blocking-sync", action="store_true",
                        help="wait on a blocking-sync event instead of torch.cuda.synchronize")
    parser.add_argument("--mode", default="trainer", choices=("trainer", "graph", "fused"))
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--check-steps", type=int, default=40)
    parser.add_argument("--batch", type=int, default=16384)
    cli = parser.parse_args()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    module = importlib.import_module(cli.module)
    device = torch.device("cuda")
    agent, step, args = build(module, cli.mode, cli.batch, device, cli.chunks, cli.block, cli.warps)
    lrs = [(1.0 - i / 50) * args.learning_rate for i in range(cli.check_steps)]
    for lr in lrs:
        step(lr)
    torch.cuda.synchronize()
    print(f"mode={cli.mode} chunks={cli.chunks} params_after_{cli.check_steps}={param_digest(agent)}", flush=True)
    for _ in range(20):
        step(1e-5)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    done = torch.cuda.Event(blocking=True)
    wall, cpu = time.perf_counter(), time.process_time()
    start.record()
    for i in range(cli.steps):
        step(1e-5)
        if i % 10 == 9:  # the trainer synchronizes once per 10-epoch iteration
            if cli.blocking_sync:
                done.record()
                done.synchronize()
            else:
                torch.cuda.synchronize()
    end.record()
    torch.cuda.synchronize()
    wall, cpu = time.perf_counter() - wall, time.process_time() - cpu
    print(f"mode={cli.mode} chunks={cli.chunks} block={cli.block}x{cli.warps} blocking={cli.blocking_sync} gpu_ms/update={start.elapsed_time(end) / cli.steps:.3f} "
          f"wall_ms/update={1e3 * wall / cli.steps:.3f} cpu_ms/update={1e3 * cpu / cli.steps:.3f}",
          flush=True)


if __name__ == "__main__":
    main()
