"""Check local integrability of the weight signal against a scalar Hessian."""
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.weight_bellman import Critics, direct_gradient, policy
from scripts.weight_belief.audit_hc import CHECKS


def jacobian(field, w):
    # Independent rows: a summed output gives one Jacobian per example.
    return torch.stack([torch.autograd.grad(x, w, retain_graph=True)[0].flatten(1)
                        for x in field.flatten(1).sum(0)], dim=1)


def asymmetry(j):
    return (j - j.mT).flatten(1).norm(dim=1) / (2 * j.flatten(1).norm(dim=1).clamp_min(1e-15))


def main():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    model = Critics(17, 6).double().cuda().requires_grad_(False)
    with SummaryWriter(f"runs/Audit__weight_integrability__1__{int(time.time())}") as log:
        for version in (1, 2):
            folder = sorted(Path("runs").glob(f"Audit__hc_weight_slope_v{version}__1__*"))[-1]
            for i in CHECKS:
                data = torch.load(folder / f"state_{i}.pt", map_location="cpu", weights_only=False)
                model.load_state_dict(data["target"])
                s = torch.as_tensor(data["obs"], device="cuda", dtype=torch.float64)
                w = data["w"].double().cuda().requires_grad_()
                a = policy(s, w)
                q1, q2, h = model(s, w, a)
                true, da = torch.autograd.grad(torch.minimum(q1, q2).sum(), (w, a), create_graph=True)
                g = direct_gradient(s, w, da) + h
                with torch.enable_grad():
                    reference = asymmetry(jacobian(true, w))
                    actual = asymmetry(jacobian(g, w))
                assert reference.max() < 1e-9 and actual.isfinite().all()
                print(version, i, "median_skew", actual.median().item(),
                      "reference_max", reference.max().item(), flush=True)
                log.add_scalar(f"v{version}/median_skew", actual.median(), data["step"])
                log.add_scalar(f"v{version}/reference_max", reference.max(), data["step"])


if __name__ == "__main__":
    main()
