"""Evaluate matched offers, including difficult and reversed signal sources."""
import json
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from cleanrl.shared.runtime import configure_runtime
from scripts.weight_belief.recursive_v1 import DELAYS, RATES, evaluate, fit, train


def main():
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(1)
    folder = Path("runs") / f"Toy__weight_belief_diagnose_v1__1__{int(time.time())}"
    fits = fit(torch.Generator(device="cuda").manual_seed(1))
    print("calibration", fits[-1].tolist(), "target", [2*p-1 for p in RATES])
    report = {}
    with SummaryWriter(str(folder)) as log:
        for mode, a, d in [(m, .94, .08) for m in ("value", "gradient", "blind", "short", "long")] + [
            ("long", .94, 0.), ("long", .995, .08), ("long", .995, 0.),
            ("gradient", .8, .08), ("value", .8, .08)
        ]:
            key = f"{mode}_a{a}_d{d}"
            rule = train(mode, fits, log, retention=a, distraction=d)
            report[key] = {}
            for h in (*DELAYS, 512):
                metrics = evaluate(rule, mode, fits, h)
                report[key][h] = metrics
                for name, value in metrics.items():
                    if isinstance(value, float):
                        log.add_scalar(f"{key}/{name}", value, h)
            result = report[key][128]
            print(key, "expected, oracle, regret, decision error, retention, nuisance, 512 expected",
                  *(round(result[n], 7) for n in ("expected", "oracle", "regret", "decision_error", "retention", "distractor")),
                  round(report[key][512]["expected"], 6), flush=True)
    (folder / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
