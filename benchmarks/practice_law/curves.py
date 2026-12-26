"""Hopper and Walker learning curves as (steps, return) pairs. Never touches HalfCheetah.

mlq submit --name practice_law_curves --max-parallel-runs 12 --cpus 1 --cwd "$PWD" -- .venv/bin/python benchmarks/practice_law/curves.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import _runs  # noqa: E402  (sets the BLAS thread count, so before numpy)
import numpy as np  # noqa: E402

STORE = Path("/var/tmp/practice_law/curves.npz")
FAMILIES = ("advcond", "advscope", "bo4", "circuit_voi", "embopt", "hindsight_opsd", "hopsd", "ltw", "pmpo", "ppo_", "q_sale", "xenv")


def main():
    store = {}
    for run in sorted((ROOT / "runs").iterdir()):
        name = run.name
        if not re.match(r"(Hopper|Walker2d)-v4__", name) or "warp_audit" in name:
            continue
        steps, pay = _runs.load_scalars(run, {_runs.RETURN_TAG}).get(_runs.RETURN_TAG, (np.zeros(0), np.zeros(0)))
        if len(steps) == 0:
            continue
        last = steps.max()
        kept = len(steps) >= 1000 and last >= 3e5 and np.isfinite(pay).all()
        family = next(f for f in FAMILIES if f in name).strip("_")
        final = pay[steps > 0.9 * last].mean()
        print(f"{'keep' if kept else 'DROP'} {family:15s} {name[:70]:70s} episodes {len(steps):6d} first {steps.min():7d} steps {last:9d} final {final:7.0f}")
        if kept:
            order = np.argsort(steps, kind="stable")
            store[f"{name.split('__')[0]}|{family}|{name}"] = np.stack([steps[order], pay[order]]).astype(np.float64)
    STORE.parent.mkdir(exist_ok=True)
    np.savez(STORE, **store)


if __name__ == "__main__":
    main()
