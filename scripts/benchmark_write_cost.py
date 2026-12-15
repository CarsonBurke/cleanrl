"""Separate a writing fee from the assumption that any retention mistake is fatal.

First rerun the original generator, resetting the seed before each arm.
Then couple all single-rule trials by sharing uniforms explicitly. The clock
always advances 512 steps. Each incorrect retention decision independently
erases the cue with probability hazard. At zero hazard this is a pure delay.
The objective is the final match reward minus the optional fee.
"""
import torch

from cleanrl.shared.runtime import configure_runtime
from scripts.benchmark_persistent_writer import train


def coupled(batch=512, replicas=16, horizon=512):
    torch.manual_seed(1)
    settings = torch.tensor([[hazard, fee] for hazard in (0., .01, .1, 1.)
                             for fee in (0., .1)], device="cuda")
    hazard, fee = settings.T[:, :, None]
    logits = torch.nn.Parameter(torch.zeros(len(settings), replicas, 2, device="cuda"))
    optimizer = torch.optim.Adam([logits], lr=.06, fused=True)
    for _ in range(600):
        p, q = logits.detach().sigmoid().unbind(-1)
        wrote = torch.rand(batch, 1, replicas, device="cuda") < p
        correct = torch.zeros_like(wrote, dtype=torch.float32)
        for start in range(0, horizon, 32):
            uniforms = torch.rand(min(32, horizon-start), batch, 1, replicas, device="cuda")
            correct += (uniforms < q).sum(0)
        # Conditional on the sampled actions, avoid drawing 512 extra hazards.
        survival = (1 - hazard).pow(horizon - correct)
        survives = torch.rand(batch, 1, replicas, device="cuda") < survival
        fallback = torch.rand(batch, 1, replicas, device="cuda") < .5
        reward = ((survives & wrote) | fallback).float() - fee * wrote
        scores = torch.stack((wrote.float() - p, correct - horizon * q), -1)
        advantage = (reward - reward.mean(0)) * (batch / (batch - 1))
        gradient = (scores * advantage.unsqueeze(-1)).mean(0)
        optimizer.zero_grad(set_to_none=True)
        (-(logits * gradient).sum()).backward()
        optimizer.step()
    p, q = logits.detach().sigmoid().double().unbind(-1)
    accuracy = .5 + .5 * p * (1 - hazard.double() * (1 - q)).pow(horizon)
    for i, (risk, price) in enumerate(settings.tolist()):
        print(f"hazard={risk:.2f} fee={price:.1f} write={p[i].mean():.5f} "
              f"accuracy={accuracy[i].mean():.5f} above95={int((accuracy[i]>.95).sum())}/{replicas}")


if __name__ == "__main__":
    configure_runtime()
    for types in (1, 4, 16):
        for blocks in (512 // types, 1):
            for fee in (0., .1):
                train(types=types, blocks=blocks, fee=fee)
    coupled()
