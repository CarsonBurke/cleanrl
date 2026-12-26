"""L and S of every arm of a stacked run, and of each kind against the control (reading 2 of RECORDING.md; definitions of benchmarks/one_rule/DESIGN.md).
L: pay of all episodes, in millions; broken ones count 0, those above 26,000 count 26,000. S: the pay self saved at that step over 200 episodes without noise from
seeds 70000 on, broken ones and those above 26,000 counted 0. p: exact permutation of the arms of a kind and the control's, one-sided (kind above control).
usage: python benchmarks/whole_life_v1/scores.py EXP_NAME [STEP ...] [--threads N]"""

import argparse
import glob
import json
import os
import re
import sys
from itertools import combinations

import numpy as np
import torch

sys.path.insert(0, ".")
from cleanrl.shared.hc_lives import Bodies  # noqa: E402

CAP, N = 26000, 200
parser = argparse.ArgumentParser()
parser.add_argument("name"), parser.add_argument("steps", type=int, nargs="*", default=[200000, 500000]), parser.add_argument("--threads", type=int, default=10)
args = parser.parse_args()


def flat(saved):
    """The weights that act, as hc_lives.c reads them."""
    encoder, actor = saved["fixed_encoder"], saved["actor"]
    parts = [encoder[f"zs{i}.{p}"].T for i in (1, 2, 3) for p in ("weight", "bias")] + [actor[f"l{i}.{p}"].T for i in (0, 1, 2) for p in ("weight", "bias")]
    parts += [torch.cat([actor[f"l3.{p}"], actor[f"l3_logstd.{p}"]]).T for p in ("weight", "bias")]
    return torch.cat([x.reshape(-1) for x in parts]).numpy().astype(np.float32)


def standard(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    policy, want = flat(saved), np.asarray(saved["want"], np.float32)
    lives, _, _ = Bodies([70000 + i for i in range(N)], [1] * N, seeded_start=True).live(range(N), policy=[policy] * N, wants=[want] * N, threads=args.threads)
    pay, broke = np.array([x.pay for x in lives]), np.array([x.broke for x in lives], bool)
    return np.where(broke | (pay > CAP), 0, pay).mean(), int(broke.sum()), int((~broke & (pay > CAP)).sum())


kinds = {}
print("| arm | L | broken, above 26k | " + " | ".join(f"S at {s // 1000}k (broken, above 26k of {N})" for s in args.steps) + " |\n|" + "---|" * (3 + len(args.steps)))
for run in sorted(glob.glob(f"runs/HalfCheetah-v4__{args.name}_*__*__*")):
    arm = re.search(rf"__{re.escape(args.name)}_(.+)__\d+__\d+$", run)[1]
    rows = [json.loads(line) for line in open(f"{run}/episodes.jsonl")]
    pay, broke = np.array([r["pay"] for r in rows]), np.array([r["broke"] for r in rows])
    life, cells = (np.minimum(pay, CAP) * ~broke).sum() / 1e6, []
    scores = [standard(f"{run}/pay_{s}.cleanrl_model") if os.path.exists(f"{run}/pay_{s}.cleanrl_model") else (np.nan, 0, 0) for s in args.steps]
    note = f" FAILED at {rows[-1]['step']}" if os.path.exists(f"{run}/failed.txt") else ""
    print(f"| {arm}{note} | {life:.2f} | {broke.sum()}, {((pay > CAP) & ~broke).sum()} | " + " | ".join(f"{s:,.0f} ({b}, {a})" for s, b, a in scores) + " |", flush=True)
    kinds.setdefault(arm.rsplit("_", 1)[0], []).append([life, *(s for s, _, _ in scores)])
kinds = {kind: np.array(x) for kind, x in kinds.items()}
for i, what in enumerate(["L", *(f"S at {s // 1000}k" for s in args.steps)]):
    line = []
    for kind, x in kinds.items():
        text = f"{kind} {x[:, i].mean():,.2f} (sd {x[:, i].std(ddof=1):,.2f})" if len(x) > 1 else f"{kind} {x[0, i]:,.2f}"
        if kind != "control" and "control" in kinds:
            both = np.concatenate([x[:, i], kinds["control"][:, i]])
            gaps = [both[list(c)].mean() - np.delete(both, list(c)).mean() for c in combinations(range(len(both)), len(x))]
            text += f", p {np.mean(np.array(gaps) >= gaps[0] - 1e-9):.3f}"
        line.append(text)
    print(f"{what}: " + "; ".join(line))
