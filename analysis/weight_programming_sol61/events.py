"""TensorWatch-visible evaluation events; the x axis is candidate index, not training."""
from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import time
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "benchmarks/weight_programming_sol61"
WRITERS = {}
VIEWS_DIRTY = False


@atexit.register
def close_writers():
    for writer in WRITERS.values():
        writer.close()
    if VIEWS_DIRTY:
        from analysis.weight_programming_sol61.evaluation_views import publish
        publish()


def log_evaluation(source, report, spec, mode, entry):
    global VIEWS_DIRTY
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    pointer = ARTIFACTS / "tensorboard_run.txt"
    if not pointer.exists():
        name = f"HalfCheetah-v4__weight_programming_sol61_eval__1__{int(time.time())}"
        pointer.write_text(str(ROOT / "runs" / name) + "\n")
    run = Path(pointer.read_text().strip())
    ledger = ARTIFACTS / "tensorboard_logged.json"
    logged = json.loads(ledger.read_text()) if ledger.exists() else {}
    result_hash = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()
    key = f"{Path(source).resolve()}|{report['seed']}|{report['episodes']}|{spec}|{mode}|{result_hash}"
    if key in logged:
        return run
    index = len(logged)
    split = "heldout" if report["seed"] >= 710000 else "exploratory"
    manifest = report["arms"][spec]["manifest"]
    parameters = manifest["actor_scalars"] + sum(manifest.get("added_parameters", {}).values())
    if run not in WRITERS:
        WRITERS[run] = SummaryWriter(str(run))
    writer = WRITERS[run]
    if writer:
        writer.add_text("protocol/x_axis", "Each step is one candidate/action-rule evaluation. No RL training takes place.", 0)
        writer.add_text("eval/candidate", f"{split}: {spec}, action={mode}, reset seeds={report['seed']}..{report['seed'] + report['episodes'] - 1}", index)
        writer.add_scalar(f"eval/{split}/{mode}/return_mean", entry["return"]["mean"], index)
        writer.add_scalar(f"eval/{split}/{mode}/return_sem", entry["return"]["sem"], index)
        writer.add_scalar(f"eval/{split}/{mode}/return_min", entry["return"]["min"], index)
        writer.add_scalar("eval/episode_count", entry["return"]["n"], index)
        writer.add_scalar("eval/seconds", entry["seconds"], index)
        writer.add_scalar("eval/fail_count_below_5000", entry["fails"], index)
        writer.add_scalar("model/actor_parameters", parameters, index)
        bias_adds = sum(count for key, count in manifest.get("added_parameters", {}).items() if key.endswith(".bias"))
        writer.add_scalar("model/partial_arithmetic_ops", manifest.get("affine_flops", 26476 + bias_adds), index)
        writer.flush()
    logged[key] = index
    ledger.write_text(json.dumps(logged, indent=2) + "\n")
    VIEWS_DIRTY = True
    return run


def log_runtime_metrics(report):
    run = Path((ARTIFACTS / "tensorboard_run.txt").read_text().strip())
    if run not in WRITERS:
        WRITERS[run] = SummaryWriter(str(run))
    writer = WRITERS[run]
    ledger = json.loads((ARTIFACTS / "tensorboard_logged.json").read_text())
    index = len(ledger)
    writer.add_text("runtime/protocol", "Actor-only batch-16 latency, 1000 forwards; CUDA replay includes the device input copy. This point follows the candidate evaluations.", index)
    for name, metrics in report["actors"].items():
        for key in ("capture_seconds", "capture_allocated_bytes", "logit_max_abs_error"):
            writer.add_scalar(f"runtime/{name}/{key}", metrics[key], index)
        for mode in ("eager", "replay"):
            writer.add_scalar(f"runtime/{name}/{mode}_us", metrics[mode]["wall_us_per_forward"], index)
    writer.flush()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--runtime", type=Path)
    args = parser.parse_args()
    if args.rebuild:
        run = Path((ARTIFACTS / "tensorboard_run.txt").read_text().strip())
        if run.parent != ROOT / "runs" or "weight_programming_sol61_eval" not in run.name:
            raise ValueError("Refusing to rebuild an unrelated run")
        for event in run.glob("events.out.tfevents.*"):
            event.unlink()
        (ARTIFACTS / "tensorboard_logged.json").unlink(missing_ok=True)
    for path in args.reports:
        report = json.loads(path.read_text())
        for spec, arm in report["arms"].items():
            for mode, entry in arm["modes"].items():
                run = log_evaluation(path, report, spec, mode, entry)
    if args.runtime:
        log_runtime_metrics(json.loads(args.runtime.read_text()))
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    events = EventAccumulator(str(run), size_guidance={"scalars": 0}).Reload()
    points = sorted((point for tag in events.Tags()["scalars"] if tag.endswith("/return_mean")
                     for point in events.Scalars(tag)), key=lambda point: point.step)
    print(json.dumps({"run": str(run), "return_points": len(points),
                      "last_point": {"step": points[-1].step, "value": points[-1].value},
                      "scalar_tags": events.Tags()["scalars"]}), flush=True)


if __name__ == "__main__":
    main()
