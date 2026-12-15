"""Forward-only fitted continuation gradient. BPTT is an audit reference only."""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from . import credit_v2 as audit
from .forward_v1 import BIAS, BUY, D, K, N, READ, Sensitivity, change, initial, logit


@torch.no_grad()
def block(batch, t, tail, baseline):
    states, signs, buys, _, scores = batch
    out = []
    for i in range(0, len(scores), 128):
        ix = slice(i, i+128)
        w = states[t][ix]
        trace = Sensitivity(w)
        g = torch.zeros_like(tail[ix, 1:])
        eligibility = torch.zeros_like(g)
        for step in range(t, t+audit.BLOCK):
            a = buys[ix, step]
            if step < N:
                score = (logit(w).sigmoid()-a)[:, None]*trace.read(w, BUY)
                eligibility += score
                g -= score*baseline[step]
            x = a*signs[ix, step]
            trace.propagate(w, x)
            w = w + change(w, x)
            if step >= audit.DELAY:
                j = step-audit.DELAY
                residual = (w[:, BIAS, :D]*w[:, READ, :D]).sum(1)-buys[ix, j]*signs[ix, j]
                g.addcmul_(trace.read(w, READ), 2*residual[:, None])
            g.addcmul_(eligibility, scores[ix, step:step+1])
        # Pull the predicted terminal derivative through the compressed
        # sensitivity. Include the continuation return for earlier decisions.
        value = tail[ix, :1]
        future = tail[ix, 1:].view_as(w)
        direct = future.clone()
        direct[:, BIAS] = 0
        g += direct.flatten(1) + (future[:, BIAS:BIAS+1] @ trace.s).squeeze(1)
        g += eligibility*value
        out.append(torch.cat((value+scores[ix, t:t+audit.BLOCK].sum(1, keepdim=True), g), 1))
    return torch.cat(out)


def evaluate(w):
    torch.manual_seed(1)
    bank = audit.collect(w, audit.FIT, transition=change)
    baseline = audit.suffix(audit.collect(w, audit.FIT, transition=change)[-1]).mean(0)
    tail = audit.zero_tail(bank)
    for t in reversed(range(2*audit.BLOCK, audit.END, audit.BLOCK)):
        target = block(bank, t, tail, baseline)
        model = audit.fit_model(bank[0][t], target)
        tail = audit.predict(model, bank[0][t])
    del bank
    test = audit.collect(w, audit.GROUPS*audit.REPEATS, paired=True, transition=change)
    tail = audit.predict(model, test[0][2*audit.BLOCK])
    estimate = block(test, audit.BLOCK, tail, baseline)[:, 1:]
    ref = audit.gradient(test, audit.BLOCK, audit.END, audit.zero_tail(test), baseline, transition=change)[:, 1:]
    a = estimate.reshape(audit.GROUPS, audit.REPEATS, -1)
    b = ref.reshape_as(a)
    result = audit.stats(a,b)
    def centered(g):
        return (g.mean(1)-g.mean((0, 1))).flatten()
    result["centered_cos"] = float(torch.nn.functional.cosine_similarity(centered(a), centered(b), dim=0))
    result["centered_error"] = float((centered(a)-centered(b)).norm()/centered(b).norm())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    folder = Path("runs") / f"Toy__forward_tail__1__{int(time.time())}"
    with SummaryWriter(str(folder)) as writer:
        results = {}
        for checkpoint in [None, *args.checkpoints]:
            w = initial().detach() if checkpoint is None else torch.load(checkpoint, map_location="cuda", weights_only=True)
            label = checkpoint.parent.name if checkpoint else "initial"
            results[label] = evaluate(w)
            print(label, results[label], flush=True)
            for key, v in results[label].items():
                writer.add_scalar(label+"/"+key, v, 0)
            (folder/"results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
