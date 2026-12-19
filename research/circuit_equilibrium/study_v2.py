"""Exact feature-space equivalence and held-out 40-bit composition."""
import time

import torch
from torch.utils.tensorboard import SummaryWriter

import study_v1 as study
from equilibrium_v1 import Circuit
from kernel_v2 import ProductCircuit
from study_v1 import CUTS, DEVICE, SHAPE, product, record


def equivalence():
    data = torch.randn(1024, 4, 4, **DEVICE).sign()
    x = product(*data.unbind(1))
    y = x[:, 0] + x[:, 23] - x[:, 153] + 0.1 * torch.randn(len(x), **DEVICE)
    n = 384
    explicit = Circuit(SHAPE, CUTS, 0.04)
    explicit.observe(x[:n], y[:n])
    record("explicit", **explicit.settle(tolerance=1e-9))
    implicit = ProductCircuit(data[:n], [cut[:2] for cut in CUTS], 0.04)
    record("implicit", **implicit.settle(y[:n], tolerance=1e-9))
    for key, selection in (("train", slice(n)), ("heldout", slice(n, None))):
        diff = implicit.predict(data[selection]) - explicit.predict(x[selection])
        record(key, rms=float(diff.square().mean().sqrt()), max_abs=float(diff.abs().max()))


def composition():
    # Each group emits a distinct 10-bit word. Interleave bits so that
    # the true cut joins two nonadjacent groups. The two hidden functions
    # are random tables, not linear combinations of individual input bits.
    ids = torch.cartesian_prod(*[torch.arange(4, device="cuda") for _ in range(4)])
    codes = torch.stack([torch.randperm(1024, device="cuda")[:5] for _ in range(4)])
    left = torch.randn(16, **DEVICE).sign()
    right = torch.randn(16, **DEVICE).sign()
    y = left[4 * ids[:, 0] + ids[:, 2]] * right[4 * ids[:, 1] + ids[:, 3]]

    def encode(indices):
        words = codes[torch.arange(4, device="cuda"), indices]
        bits = (words[:, None, :] >> torch.arange(10, device="cuda")[None, :, None]) & 1
        return torch.eye(2, **DEVICE)[bits.flatten(1)]

    data = encode(ids)
    cold_ids = ids.clone()
    cold_ids[:, 0] = 4
    cold = encode(cold_ids)
    cuts = [[i for i in range(40) if i % 4 in perm[:2]] for perm in CUTS]
    order = torch.randperm(len(y), device="cuda")
    for n in (48, 96, 160):
        train, test = order[:n], order[n:]
        for name, partitions in (("all", cuts), ("missing", cuts[::2]), ("oracle", [cuts[1]])):
            model = ProductCircuit(data[train], partitions, cost=0.0025)
            stats = model.settle(y[train])
            pred = model.predict(data[test])
            record(name, n=n, mse=float((pred-y[test]).square().mean()),
                   accuracy=float((pred.sign() == y[test]).double().mean()),
                   unseen_max=float(model.predict(cold).abs().max()), **stats)


if __name__ == "__main__":
    torch.manual_seed(1)
    with SummaryWriter(f"runs/Circuit__circuit_equilibrium_v2__1__{int(time.time())}") as study.writer, torch.no_grad():
        equivalence()
        composition()
