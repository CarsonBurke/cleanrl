"""Fuse the five projector iterations with the measured FP32 sum schedules."""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from analysis.weight_programming_sol61.orbit_landing_commit_v1 import CommitLanding, main
from analysis.weight_programming_sol61.orbit_landing_gate_v1 import load_landing


@triton.jit
def _project(matrix, grad, initial, low, high, output, interleave: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, 8)
    use = lane < 6
    pointer = row * 6 + lane
    delta = tl.load(initial + pointer, use, 0.0)
    bias = tl.load(grad + pointer, use, 0.0)
    lower = tl.load(low + pointer, use, 0.0)
    upper = tl.load(high + pointer, use, 0.0)
    for _ in tl.static_range(5):
        a = tl.full((8,), 0.0, tl.float32)
        b = tl.full((8,), 0.0, tl.float32)
        for k in tl.static_range(3):
            if interleave:
                i, j = 2 * k, 2 * k + 1
            else:
                i, j = k, k + 3
            x = tl.load(matrix + row * 36 + lane * 6 + i, use, 0.0)
            y = tl.load(matrix + row * 36 + lane * 6 + j, use, 0.0)
            vi = tl.sum(tl.where(lane == i, delta, 0.0), 0)
            vj = tl.sum(tl.where(lane == j, delta, 0.0), 0)
            a = tl.fma(x, vi, a)
            b = tl.fma(y, vj, b)
        delta = tl.minimum(tl.maximum(a + b - bias, lower), upper)
    tl.store(output + pointer, delta, use)


class ProjectorLanding(CommitLanding):
    def project(self, matrix, grad, delta, lower, upper):
        n = len(delta)
        if n not in (16, 160, 3072):
            return super().project(matrix, grad, delta, lower, upper)
        out = torch.empty_like(delta)
        _project[(n,)](matrix, grad, delta, lower, upper, out, n == 16,
                       num_warps=1, enable_fp_fusion=False)
        return out


def load_projector(path, episodes, *, track_metrics=False):
    policy, saved = load_landing(path, episodes, track_metrics=track_metrics, actor_type=ProjectorLanding)
    if tuple(policy.actor.phase_five or ()) != (0.225, 0.18) or policy.actor.bank_path.shape[0] < 3:
        raise ValueError("Projector fast path requires the frozen landing controller")
    return policy, saved


def load_fast(path, episodes, *, track_metrics=False):
    from analysis.weight_programming_sol61.orbit_source_pair_v1 import pair_source
    policy, saved = load_projector(path, episodes, track_metrics=track_metrics)
    pair_source(policy.actor)
    return policy, saved


if __name__ == "__main__":
    main(load_projector, label="landing_projector")
