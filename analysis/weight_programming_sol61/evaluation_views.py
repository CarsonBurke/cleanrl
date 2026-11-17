"""Publish each evaluation as a native TensorBoard scalar series."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter
from torch.utils.tensorboard.summary import hparams

from analysis.weight_programming_sol61.events import ARTIFACTS, ROOT

RUN = ROOT / "runs" / "HalfCheetah-v4__weight_programming_sol61_native_comparisons"

def read_points(ledger_path):
    ledger = json.loads(ledger_path.read_text())
    run = (ledger_path.parent / "tensorboard_run.txt").read_text().strip()
    events = EventAccumulator(run, size_guidance={"scalars": 0}).Reload()
    stats = {}
    for tag in events.Tags()["scalars"]:
        if tag.startswith("eval/") and tag.endswith(("/return_mean", "/return_sem")):
            stats[tag] = {p.step: p.value for p in events.Scalars(tag)}
    for key, index in sorted(ledger.items(), key=lambda pair: pair[1]):
        path, seed, count, actor, mode, _ = key.split("|")
        split = "heldout" if int(seed) >= 710000 else "exploratory"
        prefix = f"eval/{split}/{mode}/return"
        yield (index, Path(path).name, int(seed), int(count), actor, mode,
               {metric: stats[f"{prefix}_{metric}"][index] for metric in ("mean", "sem")})



def publish():
    counts = {"exploratory": 0, "heldout": 0}
    for index, file, seed, count, actor, mode, stats in read_points(ARTIFACTS / "tensorboard_logged.json"):
        split = "heldout" if seed >= 710000 else "exploratory"
        counts[split] += 1
        block = f"{seed}-{seed + count - 1}__{Path(file).stem}"
        label = re.sub(r"[^a-zA-Z0-9_.=-]", "_", actor)
        run = RUN / split / block / f"{index:04d}__{label}__{mode}"
        existing = list(run.glob("events.out.tfevents.*"))
        if existing:
            events = EventAccumulator(str(run)).Reload()
            if "charts/episodic_return" in events.Tags()["scalars"]:
                continue
        tags = {"charts/episodic_return": stats["mean"], "eval/return_sem": stats["sem"]}
        params = {"split": split, "block": block, "controller": actor, "action_rule": mode,
                  "episodes": count, "evaluation_index": index}
        with SummaryWriter(str(run)) as writer:
            experiment, start, end = hparams(params, tags)
            file_writer = writer.file_writer
            file_writer.add_summary(experiment)
            file_writer.add_summary(start)
            for tag, value in tags.items():
                writer.add_scalar(tag, value, index)
            file_writer.add_summary(end)
    return RUN, counts


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(publish())


if __name__ == "__main__":
    main()
