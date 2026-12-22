"""Re-scores credit_kernel.py's lag kernels on the tangent space of the retracted weights, which is what an update can move.
Rows of gate/up/head and columns of down are unit-norm, so the radial part of any gradient is discarded by the retraction."""
import sys
from pathlib import Path

import numpy as np
import torch

GAMMA = 0.99
AXES = {"gate.weight": 1, "up.weight": 1, "down.weight": 0, "head.0.weight": 1}  # axis the unit norm is taken over


def project(c, state):
    out, offset = c.copy(), 0
    for name, value in state["actor"].items():
        w = value.double().numpy()
        size = w.size
        axis = next((a for key, a in AXES.items() if name.endswith(key)), None)
        if axis is not None:
            block = out[..., offset:offset + size].reshape(*out.shape[:-1], *w.shape)
            radial = (block * w).sum(-1 if axis == 1 else -2, keepdims=True)
            block -= radial * w
            out[..., offset:offset + size] = block.reshape(*out.shape[:-1], size)
        offset += size
    return out


def order(state):
    # credit_kernel.py flattened in actor.blocks() order; reorder the state dict to match it.
    names = ["first.0.gate.weight", "first.0.up.weight", "first.0.down.weight", "second.0.gate.weight", "second.0.up.weight",
             "second.0.down.weight", "head.0.weight", "head.0.bias", "readout_gain"]
    return {"actor": {n: state["actor"][n] for n in names}}


for npz, ckpt in zip(sys.argv[1::2], sys.argv[2::2]):
    state = order(torch.load(ckpt, map_location="cpu", weights_only=False))
    c = np.load(npz)["c"]
    for label, arr in (("raw", c), ("tangent", project(c, state))):
        a, b = arr
        g = GAMMA ** np.arange(a.shape[0])
        Ga, Gb = (g[:, None] * a).sum(0), (g[:, None] * b).sum(0)
        den = 2 * (Ga * Gb).sum()
        share = [g[k] * (a[k] @ Gb + b[k] @ Ga) / den for k in range(8)]
        cap = {}
        for lam in (0.8, 0.95):
            w = (GAMMA * lam) ** np.arange(a.shape[0])
            Ka, Kb = (w[:, None] * a).sum(0), (w[:, None] * b).sum(0)
            cap[lam] = round(float((Ka @ Gb + Kb @ Ga) / den), 2)
        print(Path(npz).stem[-22:], label, "Gpow %.2e" % (den / 2), "lags0-7", np.round(share, 2), "captured", cap)
