"""Skip the tracking subgraph when no row can enter or remain on the orbit."""
from __future__ import annotations

import argparse
import ctypes
import functools
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from analysis.weight_programming_sol61.compiled import ConcentrationReference, actor_latency
from analysis.weight_programming_sol61.events import ROOT
from analysis.weight_programming_sol61.graph import CapturedActor
from analysis.weight_programming_sol61.orbit_capture_v2 import Reference, evaluate
from analysis.weight_programming_sol61.orbit_ramp_packed_v1 import load_packed
from analysis.weight_space import core


@functools.cache
def library():
    source = Path(__file__).with_name("orbit_conditional.cu")
    major, minor = torch.cuda.get_device_capability()
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "cleanrl" / "orbit-conditional"
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / f"{core.sha256(source)[:16]}-sm{major}{minor}.so"
    if not binary.exists():
        scratch = binary.with_suffix(f".{os.getpid()}.so")
        try:
            subprocess.run(["nvcc", "-O3", "-shared", "-Xcompiler=-fPIC", f"-arch=sm_{major}{minor}",
                            "--cudart=shared", "-Xlinker=-rpath=/opt/cuda/lib64",
                            str(source), "-o", str(scratch)], check=True)
            scratch.replace(binary)
        finally:
            scratch.unlink(missing_ok=True)
    lib = ctypes.CDLL(str(binary))
    ptr = ctypes.c_void_p
    lib.build_dispatch.argtypes = [ctypes.POINTER(ptr), *([ptr] * 10), ctypes.c_int, ctypes.c_float]
    lib.build_dispatch.restype = ctypes.c_int
    lib.launch_dispatch.argtypes = [ptr, ptr]
    lib.launch_dispatch.restype = ctypes.c_int
    lib.destroy_dispatch.argtypes = [ptr]
    lib.destroy_dispatch.restype = None
    lib.dispatch_error.argtypes = [ctypes.c_int]
    lib.dispatch_error.restype = ctypes.c_char_p
    return lib


class ConditionalActor:
    """Graph replay with an optional exact tracking subgraph.

    The skipped branch reports zero in the diagnostic RMS column. Output
    storage is overwritten on the next call. CUDA graph state is lockstep.
    """
    @torch.no_grad()
    def __init__(self, actor, example):
        if (example.device.type != "cuda" or example.dtype != torch.float32
                or example.ndim != 2 or example.shape[1] != 34 or len(example) != len(actor.phase)
                or example.device.index != torch.cuda.current_device()):
            raise ValueError("Expected a float32 CUDA batch of 34 columns")
        if actor.phase_five is None or actor.phase_three is not None or type(actor).__name__ != "PackedRamp":
            raise ValueError("Conditional gate is defined for the frozen two-phase packed controller")
        self.actor = actor
        self.input = example.contiguous().clone()
        self.source = example.new_empty((len(example), 6))
        self.output = example.new_empty((len(example), 9))
        self.dispatches = torch.zeros((), dtype=torch.int64, device=example.device)
        self.lib = library()
        self.handle = ctypes.c_void_p()
        self.prefix = torch.cuda.CUDAGraph(keep_graph=True)
        self.body = torch.cuda.CUDAGraph(keep_graph=True)
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.source.copy_(actor.source(self.input[:, :17]))
            self.output.copy_(actor.track(self.input[:, 17:], self.source))
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.prefix, stream=stream):
            self.source.copy_(actor.source(self.input[:, :17]))
        with torch.cuda.graph(self.body, stream=stream):
            self.output.copy_(actor.track(self.input[:, 17:], self.source))
        status = self.lib.build_dispatch(
            ctypes.byref(self.handle), self.prefix.raw_cuda_graph(), self.body.raw_cuda_graph(),
            self.input.data_ptr(), self.source.data_ptr(), actor.path.data_ptr(), actor.scale.data_ptr(),
            actor.phase.data_ptr(), actor.cooldown.data_ptr(), self.output.data_ptr(), self.dispatches.data_ptr(),
            len(example), actor.phase_five[0])
        self.check(status)
        actor.reset()

    def check(self, status):
        if status:
            raise RuntimeError(f"Conditional CUDA graph: {self.lib.dispatch_error(status).decode()}")

    @torch.no_grad()
    def __call__(self, observations):
        if (observations.shape != self.input.shape or observations.dtype != self.input.dtype
                or observations.device != self.input.device):
            raise ValueError("Conditional CUDA graph requires its original input shape and device")
        self.input.copy_(observations)
        self.check(self.lib.launch_dispatch(self.handle, torch.cuda.current_stream().cuda_stream))
        return self.output

    def __del__(self):
        if getattr(self, "handle", None):
            self.lib.destroy_dispatch(self.handle)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("endpoint", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    endpoint = json.loads(args.endpoint.read_text())
    artifact = endpoint["artifact"]
    if core.sha256(artifact) != endpoint["artifact_sha256"]:
        raise ValueError("Artifact hash mismatch")
    sample = torch.zeros((16, 34), device=core.DEVICE)
    ckpt = core.load_control()
    ref = ConcentrationReference(core.build_agent(ckpt.model).actor, 8)
    policy, _ = load_packed(artifact, 16)
    timings = {}
    for name, actor, factory in (("source", Reference(ref, core.beta_mean), CapturedActor),
                                 ("packed", policy.actor, CapturedActor),
                                 ("conditional", policy.actor, ConditionalActor)):
        graph = factory(actor, sample)
        if hasattr(actor, "reset"):
            actor.reset()
        timings[name] = actor_latency(graph, sample)["wall_us_per_forward"]
        print(name, timings[name], flush=True)
        del graph
        torch.cuda.empty_cache()
    replay, _ = load_packed(artifact, endpoint["episodes"], track_metrics=True)
    retained = []

    def capture(actor, x):
        graph = ConditionalActor(actor, x)
        retained.append(graph)
        return graph

    start = time.perf_counter()
    result = evaluate(replay.actor, replay, endpoint["episodes"], endpoint["seed"], capture_factory=capture)
    conditional_seconds = time.perf_counter() - start
    dispatches = int(retained.pop().dispatches)
    torch.cuda.empty_cache()
    original, _ = load_packed(artifact, endpoint["episodes"], track_metrics=True)
    start = time.perf_counter()
    original_result = evaluate(original.actor, original, endpoint["episodes"], endpoint["seed"])
    packed_seconds = time.perf_counter() - start
    expected = endpoint["arms"]["ramp_capture"]["modes"]["mean"]
    delta = result["return"] - np.asarray(expected["returns"])
    replay_result = {"episodes": len(delta), "differing": int(np.count_nonzero(delta)),
                     "max_abs": float(np.abs(delta).max()),
                     "packed_differing": int(np.count_nonzero(original_result["return"] - expected["returns"])),
                     "tracking_subgraph_decisions": dispatches, "conditional_seconds": conditional_seconds,
                     "packed_seconds": packed_seconds,
                     "top_streak_differing": int(np.count_nonzero(
                         replay.actor.top_max.cpu().numpy() - expected["longest_top_streak"]))}
    run = ROOT / "runs" / f"HalfCheetah-v4__weight_programming_sol61_conditional_graph__1__{int(time.time())}"
    report = {"endpoint_sha256": core.sha256(args.endpoint), "code_sha256": core.sha256(__file__),
              "kernel_sha256": core.sha256(Path(__file__).with_name("orbit_conditional.cu")),
              "replay": replay_result, "batch16_graph_us_inactive": timings, "tensorboard_run": str(run)}
    core.write_json(args.output, report)
    with SummaryWriter(str(run)) as writer:
        writer.add_scalar("diagnostics/return_differing", replay_result["differing"], 0)
        for name, val in timings.items():
            writer.add_scalar(f"runtime/{name}/inactive_graph_us", val, 0)
    print(replay_result, flush=True)


if __name__ == "__main__":
    main()
