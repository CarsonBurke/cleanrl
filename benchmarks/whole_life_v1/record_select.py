"""Which form of law, chosen inside each prefix: fitted on its first three quarters, judged on its last quarter. See RECORD_KNOWS.md.
usage (repo root): record_select.py FORM WIDTH SEVERAL UPDATES RATES DECAYS NOISES [DEPTH]     lists with commas; every mix of rate, decay and noise is one member per prefix"""

import itertools
import json
import os
import sys
import time

import numpy as np
import torch

sys.path[:0] = [".", "benchmarks/whole_life_v1"]
from cleanrl.shared.runtime import configure_runtime  # noqa: E402
from record_law import OUT, Laws, Records, driven, fit, starts  # noqa: E402

PREFIXES = [("plain", 26), ("plain", 50), ("plain", 100), ("plain", 200), ("relived", 100)]


def main():
    configure_runtime()
    os.makedirs(OUT + "select", exist_ok=True)
    form, width, several, updates = sys.argv[1], *map(int, sys.argv[2:5])
    mixes = list(itertools.product(*(map(float, a.split(",")) for a in sys.argv[5:8])))
    depth = int(sys.argv[8]) if len(sys.argv) > 8 else 3
    heap, rng, t0 = Records(["plain", "relived"]), np.random.default_rng(1), time.time()
    parts = [(heap.episodes(n, np.arange(t * 3 // 4)), heap.episodes(n, np.arange(t * 3 // 4, t))) for n, t in PREFIXES]
    rows = [starts(a, 1) for a, _ in parts for _ in mixes]
    laws = Laws(form, heap, rows, width, depth, seeds=[1] * len(rows))
    rate, decay, noise = (np.array([m[k] for _ in parts for m in mixes]) for k in range(3))
    fit(laws, heap, [starts(a, several) for a, _ in parts for _ in mixes], updates, rate, decay, several=several, state_noise=noise, log=updates // 4)
    took = time.time() - t0
    result = {}
    for steps in (1, 10, 30, 100, 300):
        test = np.stack([starts(b, steps, rng, 512) for _, b in parts])
        said, lived, stay, _, held = driven(laws, heap, np.repeat(test, len(mixes), 0), steps)
        rms = lambda x: (x.mean(-1) - lived.mean(-1)).square().mean(-1).sqrt().reshape(len(parts), -1).cpu().numpy()  # noqa: E731
        result[steps] = dict(law=rms(said), stay=rms(stay), bias=(said - lived).mean((1, 2)).reshape(len(parts), -1).cpu().numpy(), held=held.float().mean(1).reshape(len(parts), -1).cpu().numpy())
    print(f"{form} width {width} depth {depth} several {several} updates {updates}: {took:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f}G")
    print("rate decay noise | score (100 steps, over persistence) | 1, 10, 30, 300 steps | rms at 100 by prefix", PREFIXES, "| held")
    rows = []
    for k, mix in enumerate(mixes):
        score = {h: float(np.exp(np.log(r["law"][:, k] / r["stay"][:, k]).mean())) for h, r in result.items()}
        rows.append(dict(form=form, width=width, depth=depth, several=several, updates=updates, mix=mix, score=score, law={h: r["law"][:, k].tolist() for h, r in result.items()}, bias={h: r["bias"][:, k].tolist() for h, r in result.items()}))
        print(*(f"{x:g}" for x in mix), "|", f"{score[100]:.3f}", "|", *(f"{score[h]:.3f}" for h in (1, 10, 30, 300)), "|", result[100]["law"][:, k].round(2), "|", result[100]["held"][:, k].round(2))
    print("persistence at 100:", result[100]["stay"][:, 0].round(2), "at 1:", result[1]["stay"][:, 0].round(2), " law at 1 (first mix):", result[1]["law"][:, 0].round(3))
    json.dump(rows, open(f"{OUT}select/{form}_{width}_{depth}_{several}_{updates}_{'_'.join(sys.argv[5:8])}.json", "w"))


if __name__ == "__main__":
    main()
