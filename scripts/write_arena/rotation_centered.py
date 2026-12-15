"""Repeat the held-out conditional gradient audit on the rotational writer."""
import argparse
import json
import time
from functools import partial
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from . import credit_v2 as audit
from .rotation_v1 import change, initial


def evaluate(start):
    torch.manual_seed(1)
    collect = partial(audit.collect, start, transition=change)
    bank = collect(audit.FIT)
    baseline = audit.suffix(collect(audit.FIT)[-1]).mean(0)
    models = audit.fit(bank, baseline, transition=change)
    del bank
    test = collect(audit.GROUPS*audit.REPEATS, paired=True)
    empty = audit.zero_tail(test)
    def grad(stop, tail):
        response = audit.gradient(test, audit.BLOCK, stop, tail, baseline, transition=change)
        return response[:, 1:].reshape(audit.GROUPS, audit.REPEATS, -1)
    ref = grad(audit.END, empty)
    stop = 2*audit.BLOCK
    neutral = empty.clone()
    neutral[:, 0] = baseline[stop]
    truncated = grad(stop, neutral)
    boot = grad(stop, audit.predict(models[stop], test[0][stop]))
    mean = ref.mean(1)
    shared = mean.mean(0)
    shared_share = shared.square().sum()/mean.square().sum(1).mean()
    def compare(a, b):
        a, b = a.flatten(), b.flatten()
        return dict(cosine=float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
                    relative_error=float((a-b).norm()/b.norm()))
    def centered(g):
        return g.mean(1) - g.mean((0, 1))
    shuffled = grad(stop, audit.predict(models[stop], test[0][stop]).roll(audit.REPEATS, 0))
    return {"history_only": compare(centered(boot), centered(ref)),
            "shuffled_tail": compare(shuffled.mean(1), mean),
            "summary": dict(shared_share=float(shared_share)),
            "full": compare(boot.mean(1), mean)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    folder = Path("runs") / f"Toy__rotation_centered__1__{int(time.time())}"
    records = {}
    with SummaryWriter(str(folder)) as writer:
        for name, start in (("initial", initial().detach()), ("trained", torch.load(args.checkpoint, weights_only=True, map_location="cuda"))):
            records[name] = evaluate(start)
            for key, record in records[name].items():
                for metric, value in record.items():
                    writer.add_scalar(f"{name}/{key}/{metric}", value, 0)
            print(name, records[name], flush=True)
            (folder/"results.json").write_text(json.dumps(records, indent=2, allow_nan=False))
