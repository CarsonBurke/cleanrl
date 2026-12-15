"""Locate the source of long-stream failure by intervening on write rates."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from .rotation_v1 import BIAS, COST, D, READ, change, logit


@torch.no_grad()
def evaluate(start, y, arm):
    # These are evaluation interventions. The first two leave every
    # coordinate writable and modify only the initial condition.
    w = start.clone()
    slow = torch.arange(len(start), device=start.device) != BIAS
    if arm.startswith("slower"):
        w[slow, -1] -= math.log(int(arm.split("_")[1]))
    w = w.expand(len(y), -1, -1)
    acts, guesses = [], []
    for t, sign in enumerate(y.unbind(1)):
        a = (logit(w) > 0).float()
        delta = change(w, a*sign)
        if arm in ("bias_only", "h_only"):
            delta[:, :BIAS] = 0
            delta[:, BIAS+1:] = 0
        if arm in ("h_only", "fixed_controls"):
            delta[:, BIAS, D:] = 0
        w = w + delta
        acts.append(a)
        if t >= 24:
            guesses.append((w[:, BIAS, :D]*w[:, READ, :D]).sum(-1))
    buy = torch.stack(acts[:-24], 1)
    reward = 1-(torch.stack(guesses, 1)-y[:, :-24]).square()-COST*buy
    return reward.view(len(y), -1, 64).mean((0, 2)).tolist()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    y = torch.randint(2, (512, 1048), device="cuda").float()*2-1
    start = torch.load(args.checkpoint, weights_only=True, map_location="cuda")
    folder = Path("runs") / f"Toy__write_drift__1__{int(time.time())}"
    with SummaryWriter(str(folder)) as writer:
        results = {}
        for arm in ("intact", "slower_4", "slower_16", "bias_only", "fixed_controls", "h_only"):
            scores = evaluate(start, y, arm)
            results[arm] = scores
            for i, v in enumerate(scores):
                writer.add_scalar(arm, v, 64*(i+1))
            print(arm, "first mean last", scores[0], sum(scores)/len(scores), scores[-1], flush=True)
        (folder/"results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
