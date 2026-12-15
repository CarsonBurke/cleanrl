"""Replay actual transition sequences, holding experience and outer updates constant."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from cleanrl.ppo_continuous_action_self_write_v4 import D, mv
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime


def replay_step(w, pair, v5):
    # Six independent replays per lane. Arm zero follows the measured trajectory.
    n = pair.shape[0]
    e, y = pair.repeat(6, 1, 1).unbind(1)
    query = mv(w[:, -D-1:], e)
    key = F.normalize(query[:, :D], dim=-1, eps=1e-6)
    g = torch.sigmoid(query[:, D:] - (6 if v5 else 5))
    # Third intervention uses the initial scalar rate throughout.
    g[3*n:4*n] = torch.sigmoid(g.new_tensor(-6. if v5 else -5.))
    h = torch.tanh(mv(w[:, :D], y))
    if v5:
        h = h - torch.tanh(mv(w[:, :D], e))
    target = torch.tanh(mv(w, h)) * (D ** -0.5)
    projection = mv(w, key)
    if v5:
        change = target
        # Remove just the component parallel to the current projection.
        p, z = projection[4*n:5*n], target[4*n:5*n]
        radial = p * ((p*z).sum(1, True) / p.square().sum(1, True).clamp_min(1e-12))
        change[4*n:5*n] = z - radial
    else:
        change = target - projection
        change[4*n:5*n] = -projection[4*n:5*n]
        change[5*n:] = target[5*n:]
    u = g * change
    update = u.unsqueeze(2) * key.unsqueeze(1)
    # Disable inner changes to gate, keys, or both. Preserve all outer steps.
    update[n:2*n, -1] = 0
    update[2*n:3*n, -D-1:-1] = 0
    if v5:
        update[5*n:, -D-1:] = 0
    stats = torch.stack((g[:n, 0], (2 * projection[:n] * u[:n]).sum(1), u[:n].square().sum(1)), 1)
    return w + update, stats


@torch.no_grad()
def run(root, v5):
    step = graph_compile(lambda w, pair: replay_step(w, pair, v5))
    offset = None
    results = []
    for path in sorted(root.glob("trace_*.npz")):
        with np.load(path) as bank:
            start, end, base, events = [torch.as_tensor(bank[k], device="cuda") for k in ("start", "end", "base", "events")]
        n = start.size(0)
        if offset is None:
            offset = torch.zeros_like(start).repeat(6, 1, 1)
        w = base + offset
        # Re-anchor reference each rollout to avoid accumulating FP32 roundoff.
        w[:n] = start
        history = []
        for pair in events.unbind():
            w, stats = step(w, pair)
            history.append(stats)
        offset = w - base
        history = torch.stack(history)
        arms = w.unflatten(0, (6, n))
        error = (arms[0] - end).norm() / end.norm()
        arms[0].copy_(end)
        norms = arms.flatten(2).norm(dim=2)
        hidden = arms[:, :, :D, :18].flatten(2).norm(dim=2)
        gate = history[:, :, 0]
        cross, square = history[:, :, 1:].sum(0).mean(0)
        results.append(torch.cat((norms.mean(1), norms.max(1).values, hidden.mean(1),
                                  torch.stack((gate.mean(), gate.max(), (gate > .5).float().mean(),
                                               cross, square, error, end[:, -1].norm(dim=1).max())))))
    out = torch.stack(results).cpu().numpy()
    names = ["live", "gate_fixed", "key_fixed", "rate_constant"] + (
        ["radial_removed", "key_gate_fixed"] if v5 else ["erase_only", "target_only"])
    header = [f"{kind}_{arm}" for kind in ("mean", "max", "hidden") for arm in names]
    header += ["gmean", "gmax", "fraction_above_half", "cross", "squared_update", "relative_error", "gate_norm_max"]
    np.savetxt(root / "interventions.csv", out, delimiter=",", header=",".join(header), comments="")
    print(root, "max replay relative error", out[:, -2].max())
    for i in ([0, 9, 17, 21, 25, 28] if v5 else [0, 9, 29, 59, 89, 106]):
        print(i+1, np.round(out[i], 5), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    for root in args.roots:
        run(root, "probe_v5" in root.name)
