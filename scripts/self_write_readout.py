"""Read the same observations with and without the accumulated lane writes."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cleanrl.shared.runtime import configure_runtime


@torch.no_grad()
def analyze(root):
    paths = sorted(root.glob('trace_*.npz'))
    v5 = 'probe_v5' in root.name
    chosen = [0, 9, 18, 21, 25, 28] if v5 else [0, 9, 29, 59, 89, 106]
    for i in chosen:
        with np.load(paths[i]) as bank:
            x = torch.as_tensor(bank["events"][:, :, 0], device="cuda").transpose(0, 1)
            x[..., 18:] = 0
            w = torch.as_tensor(bank["end"], device="cuda")
            base = torch.as_tensor(bank["base"], device="cuda")
        energy = torch.linalg.svdvals(w).square()
        share = (energy[:, 0] / energy.sum(1)).mean()
        print(i+1, "top share", float(share))
        for name, matrix in (("live", w), ("base", base.expand_as(w))):
            h = x @ matrix[:, :32].mT
            if v5:
                h = 32**.5 * F.normalize(F.silu(h) * (x @ matrix[:, 32:64].mT), dim=-1)
            else:
                h = h.tanh()
            y = h @ matrix[:, -46:-33].mT
            a, b = (F.softplus(y[:, :, :-1]) + 1).chunk(2, -1)
            mean = (a - b) / (a + b)
            sd = (4*a*b / ((a+b).square() * (a+b+1))).sqrt()
            stats = torch.stack([matrix.flatten(1).norm(dim=1).mean(), matrix[:, :32, :18].flatten(1).norm(dim=1).mean(),
                                 h.std(1).square().mean().sqrt(), y[..., -1].std(1).mean(), mean.std(1).square().mean().sqrt(), sd.mean()])
            print(name, stats.cpu().numpy().round(5))


if __name__ == '__main__':
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    for root in sys.argv[1:]:
        analyze(Path(root))
