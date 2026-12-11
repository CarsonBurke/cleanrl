"""Time one compiled PPO+UFO update step of ppo_continuous_action_sepclip_ufo_v<N> in isolation.

Usage: python scripts/benchmark_ufo_update.py [--module cleanrl.ppo_continuous_action_sepclip_ufo_v1]
       [--configs none,critic:learned:8,critic:pca:2] [--steps 200] [--profile critic:learned:8]
Reports mean ms per update (forward+backward+clip+both optimizers) on full-batch HalfCheetah shapes.
"""
import argparse
import importlib
import types

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


def build(module, target, mode, bottleneck, batch, device):
    args = module.Args()
    args.ufo_target, args.ufo_mode, args.ufo_bottleneck = target, mode, bottleneck
    args.num_envs, args.num_steps, args.num_minibatches = 16, batch // 16, 1
    args = module.validate_args(args)
    envs = types.SimpleNamespace(
        single_action_space=gym.spaces.Box(-1.0, 1.0, (6,), np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float32))
    agent = module.Agent(envs).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=args.learning_rate, eps=1e-5, fused=True)
    targets = {"none": (), "critic": ("critic",), "actor": ("actor",), "both": ("actor", "critic")}
    generator = torch.Generator(device=device).manual_seed(0)
    ufos = nn.ModuleDict({name: module.UFO(64, 3, args.ufo_hidden, bottleneck, generator)
                          for name in targets[target]}).to(device)
    ufo_optimizer = optim.Adam(ufos.parameters(), lr=args.ufo_lr, fused=True) if (
        mode == "learned" and len(ufos)) else None
    if ufo_optimizer is None:
        ufos.requires_grad_(False)

    def loss_model(*tensors):
        return module.ppo_loss(agent, ufos, *tensors, args)

    loss_model = torch.compile(loss_model, mode="reduce-overhead", fullgraph=True, dynamic=False)
    data = (torch.randn(batch, 17, device=device), torch.rand(batch, 6, device=device).clamp(1e-3, 1 - 1e-3),
            torch.randn(batch, device=device) - 3, torch.randn(batch, device=device),
            torch.randn(batch, device=device), torch.randn(batch, device=device),
            torch.full((), 0.3, device=device), torch.tensor([batch // 16], device=device))
    actor_params, critic_params = tuple(agent.actor.parameters()), tuple(agent.critic.parameters())

    marks = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    phases = np.zeros(3)

    def step(record=False):
        if record:
            marks[0].record()
        torch.compiler.cudagraph_mark_step_begin()
        loss, _ = loss_model(*data)
        if record:
            marks[1].record()
        optimizer.zero_grad(set_to_none=True)
        if ufo_optimizer is not None:
            ufo_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if record:
            marks[2].record()
        nn.utils.clip_grad_norm_(actor_params, 0.5, foreach=True)
        nn.utils.clip_grad_norm_(critic_params, 0.5, foreach=True)
        optimizer.step()
        if ufo_optimizer is not None:
            ufo_optimizer.step()
        if record:
            marks[3].record()
            torch.cuda.synchronize()
            phases[:] += [marks[i].elapsed_time(marks[i + 1]) for i in range(3)]
    step.phases = phases
    return step


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", default="cleanrl.ppo_continuous_action_sepclip_ufo_v1")
    parser.add_argument("--configs", default="none,critic:learned:8,critic:pca:2,critic:frozen:2")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--profile", default="")
    cli = parser.parse_args()
    module = importlib.import_module(cli.module)
    device = torch.device("cuda")
    for config in cli.configs.split(","):
        target, mode, k = (config.split(":") + ["learned", "2"])[:3]
        step = build(module, target, mode, int(k), cli.batch, device)
        for _ in range(30):
            step()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(cli.steps):
            step()
        end.record()
        torch.cuda.synchronize()
        print(f"{config:24s} {start.elapsed_time(end) / cli.steps:7.3f} ms/update", flush=True)
        for _ in range(50):
            step(record=True)
        fwd, bwd, opt = step.phases / 50
        print(f"{'':24s} synced phases: forward {fwd:.3f}  backward {bwd:.3f}  clip+optim {opt:.3f} ms", flush=True)
        if config == cli.profile:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(20):
                    step()
                torch.cuda.synchronize()
            print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=18, max_name_column_width=60))


if __name__ == "__main__":
    main()
