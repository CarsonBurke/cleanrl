"""Reconstruct v20 updates from perturbations and scores. Check saved centers."""
from pathlib import Path
import numpy as np
import torch
import tyro

from cleanrl.shared.runtime import configure_runtime
from cleanrl.weight_belief.evolved_writer_hc_v20 import (
    GENES, FEATURES, PAIRS, WRITABLE, estimate, trial_fitness,
)


@torch.no_grad()
def main(folder: Path):
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    load = lambda gen: torch.load(folder/f"center_{gen}.pt", map_location="cuda", weights_only=False)
    args = load(125)["args"]
    assert not args["carry"]
    torch.manual_seed(args["seed"])
    center = torch.randn(GENES, device="cuda")
    center[:WRITABLE] *= .15
    center[WRITABLE:] *= FEATURES ** -0.5
    opt = torch.optim.Adam([center], lr=args["lr"], maximize=True, fused=True)
    steps = []
    for gen, scores in enumerate(np.load(folder/"scores.npy")[:125], 1):
        if gen % 25 == 0:
            torch.testing.assert_close(center, load(gen)["center"], atol=1e-6, rtol=1e-6)
        noise = torch.randn(PAIRS, GENES, device="cuda")
        fit = trial_fitness(scores).mean(0)
        center.grad = estimate(noise, *torch.as_tensor(fit, device="cuda", dtype=noise.dtype).chunk(2))
        prev = center.clone()
        opt.step()
        steps.append((center-prev).square().mean().sqrt())
    print("verified center trajectory, 25-generation mean RMS step", torch.stack(steps).view(5,25).mean(1).tolist())


if __name__ == "__main__":
    tyro.cli(main)
