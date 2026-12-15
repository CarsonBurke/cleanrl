"""Paired fresh rewards and gradient quality after forward-only training."""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from .drift import evaluate
from .forward_v1 import COST, audit, data, rollout


@torch.no_grad()
def returns(w, y, u):
    scores = []
    for signs, actions in zip(y.split(512), u.split(512)):
        pred, a, _, _ = rollout(w, signs, actions, 24, True)
        scores.append((1-(pred-signs).square()-COST*a).mean(1))
    return torch.cat(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    y, u = data(8192)
    stream = torch.randint(2, (512, 1048), device="cuda").float()*2-1
    folder = Path("runs") / f"Toy__forward_check__1__{int(time.time())}"
    results = {}
    with SummaryWriter(str(folder)) as writer:
        for i, path in enumerate(args.checkpoints):
            w = torch.load(path, map_location="cuda", weights_only=True)
            score = returns(w, y, u)
            if not i:
                base = score
            windows = evaluate(w, stream, "intact")
            info = dict(net=float(score.mean()), diff=float((score-base).mean()),
                        paired_se=float((score-base).std()/len(y)**.5),
                        first=windows[0], last=windows[-1], stream_mean=sum(windows)/len(windows))
            print(path.parent.name, info, flush=True)
            writer.add_scalar("net", info["net"], i)
            results[path.parent.name] = info
        results["final_gradients"] = audit(w, "last", writer, dict(stream={}, short=dict(truncate=8)))
        (folder/"results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
