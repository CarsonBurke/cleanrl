"""Identify the FP32 accumulation order used by the six-motor batched matvec."""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import torch

from analysis.weight_space import core


def fma(acc, a, b):
    return (acc.astype(np.float64) + a.astype(np.float64) * b.astype(np.float64)).astype(np.float32)


def dot(a, b, order, accumulators):
    registers = [np.zeros(a.shape[:2], dtype=np.float32) for _ in range(accumulators)]
    for i, k in enumerate(order):
        j = i % accumulators
        registers[j] = fma(registers[j], a[:, :, k], b[:, None, k])
    result = registers[0]
    for part in registers[1:]:
        result = result + part
    return result


def identify(n):
    rng = np.random.default_rng(61)
    a = rng.normal(0.15, 0.30, (n, 6, 6)).astype(np.float32)
    b = rng.normal(0.0, 0.22, (n, 6)).astype(np.float32)
    ta, tb = (torch.as_tensor(x, device=core.DEVICE) for x in (a, b))
    expected = (ta @ tb[..., None]).squeeze(-1).cpu().numpy()
    candidates = []
    for lanes in (1, 2, 3):
        for order in itertools.permutations(range(6)):
            got = dot(a, b, order, lanes)
            candidates.append((int((got == expected).sum()), lanes, order))
    candidates.sort(reverse=True)
    return {"outputs": expected.size, "top": candidates[:10],
            "exact_count": sum(k[0] == expected.size for k in candidates),
            "sequential_exact": int((dot(a, b, range(6), 1) == expected).sum()),
            "numpy_reduce_exact": int(((a * b[:, None]).sum(-1) == expected).sum())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    report = {n: identify(n) for n in (16, 160, 3072)}
    core.write_json(args.output, {"code_sha256": core.sha256(__file__), "batch": report})
    print(report, flush=True)


if __name__ == "__main__":
    main()
