"""Stress-test trained matrices without resetting between 64-sign windows."""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from . import self_v3, rotation_v1
from .first_step import audit
from .self_intervention import replay


@torch.no_grad()
def check(model, path):
    torch.manual_seed(1)
    w = torch.load(path, weights_only=True, map_location="cuda").expand(512, -1, -1)
    y = torch.randint(2, (len(w), 1048), device="cuda").float()*2-1
    acts, predictions = [], []
    for t in range(y.size(1)):
        act = (model.logit(w) > 0).float()
        w = w + model.change(w, act*y[:, t])
        acts.append(act)
        if t >= 24:
            predictions.append((w[:, model.BIAS, :model.D]*w[:, model.READ, :model.D]).sum(-1))
    # Align each charge to its own prediction, including at window boundaries.
    buy = torch.stack(acts[:1024], 1)
    reward = 1 - (torch.stack(predictions, 1)-y[:, :1024]).square() - model.COST*buy
    def windows(value):
        return value.reshape(len(w), 16, 64).mean((0, 2)).tolist()
    return dict(net=windows(reward), buy=windows(buy))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("original", type=Path)
    parser.add_argument("rotation", type=Path)
    parser.add_argument("extra", nargs="*", type=Path)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    folder = Path("runs") / f"Toy__stream_check__1__{int(time.time())}"
    records = {"rotation_first": audit("original", rotation_v1.rollout)}
    print(records, flush=True)
    w = torch.load(args.rotation, weights_only=True, map_location="cuda")
    torch.manual_seed(1)
    y, _ = self_v3.data(2048)
    for mode in ("all", "freeze_dynamics", "swap_dynamics", "swap_except_bias"):
        scores, shift = replay(w, y, 24, mode, rotation_v1.change)
        records[mode] = float(scores.mean())
        print(mode, records[mode], flush=True)
    with SummaryWriter(str(folder)) as writer:
        for path in (args.original, args.rotation, *args.extra):
            model = self_v3 if path == args.original else rotation_v1
            key = path.parent.name
            scores = check(model, path)
            for i, v in enumerate(scores["net"]):
                writer.add_scalar(key+"/net", v, (i+1)*64)
            records[key] = scores
            print(key, scores["net"], flush=True)
            (folder/"results.json").write_text(json.dumps(records, indent=2, allow_nan=False))
