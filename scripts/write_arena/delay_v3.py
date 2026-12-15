"""Reduce sensitivity staleness by taking multiple backups per update.

An exact control uses the parallel doubling scan for both sides of the
gradient contraction. Neither variant uses the audit gradient to train.
"""
import json
import time
from pathlib import Path

from cleanrl.shared.runtime import configure_runtime

from .delay_v2 import train


if __name__ == "__main__":
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    folder = Path("runs") / f"Toy__write_delay_v3__1__{int(time.time())}"
    results = {}
    for delay in (36, 24, 39):
        for depth in (2, 4, 8, None):
            name = f"{delay}_{depth or 'exact'}"
            method = "bootstrap" if depth else "exact"
            print("backups", name, flush=True)
            try:
                results[name] = train(delay, method, folder / name, depth=depth)
            except AssertionError as error:
                results[name] = {"audit_failure": str(error)}
                print(name, results[name], flush=True)
            (folder / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
