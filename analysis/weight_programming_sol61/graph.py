"""Fixed-batch CUDA replay for a frozen actor, without an optimizing compiler."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from analysis.weight_programming_sol61.compiled import actor_latency, load_compiled
from analysis.weight_space import core


class CapturedActor:
    """The returned tensor is permanent storage overwritten on the next call."""

    @torch.no_grad()
    def __init__(self, actor, example):
        if not example.is_cuda:
            raise ValueError("CUDA input required")
        self.actor = actor  # Keep every captured weight allocation alive.
        self.input = example.clone()
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                actor(self.input)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = actor(self.input)

    @torch.no_grad()
    def __call__(self, observations):
        if (observations.shape != self.input.shape or observations.dtype != self.input.dtype
                or observations.device != self.input.device):
            raise ValueError("Captured actor requires the original batch shape and dtype")
        self.input.copy_(observations)
        self.graph.replay()
        return self.output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("artifact", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    policy, saved = load_compiled(args.artifact)
    state = core.load_control()
    source = core.build_agent(state.model)
    example = torch.randn((16, 17), device=core.DEVICE, generator=torch.Generator(device="cuda").manual_seed(61))
    result = {"artifact": str(args.artifact), "sha256": core.sha256(args.artifact),
              "code_sha256": core.sha256(__file__), "batch_size": 16, "actors": {}}
    for name, actor in (("original", source.actor), ("compiled_concentration8", policy.actor)):
        torch.cuda.synchronize()
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
        start = time.perf_counter()
        replay = CapturedActor(actor, example)
        torch.cuda.synchronize()
        capture_seconds = time.perf_counter() - start
        with torch.no_grad():
            error = (replay(example) - actor(example)).abs().max().item()
        if error != 0:
            raise AssertionError(f"Replay changed logits by {error}")
        result["actors"][name] = {"capture_seconds": capture_seconds,
                    "capture_allocated_bytes": torch.cuda.memory_allocated() - allocated,
                    "capture_reserved_bytes": torch.cuda.memory_reserved() - reserved,
                    "logit_max_abs_error": error,
                    "replay": actor_latency(replay, example), "eager": actor_latency(actor, example)}
        result["actors"][name]["replay"]["scope"] = (
            "CUDA graph actor replay including device-to-device input copy and launch gaps; "
            "excludes host transfers, observation normalization, Beta sampling and environment")
        del replay
        torch.cuda.synchronize()
    core.write_json(args.output, result)
    from analysis.weight_programming_sol61.events import log_runtime_metrics
    log_runtime_metrics(result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
