"""Compare complete seed-1 runs, including each original floating-point reduction order."""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
from _runs import load_scalars


def summarize(name):
    paths = sorted((ROOT / "runs").glob(f"HalfCheetah-v4__{name}__1__*"))
    data = load_scalars(paths[-1])
    steps, rates = data["charts/SPS"]
    if len(steps) != 487 or steps[-1] != 7995008:
        raise ValueError(f"Incomplete run {paths[-1]}")
    digest = hashlib.sha256()
    keys = []
    for tag, (x, y) in sorted(data.items()):
        if tag.startswith("timing/") or "SPS" in tag:
            continue
        keys.append(tag)
        digest.update(tag.encode())
        digest.update(x.tobytes())
        digest.update(y.tobytes())
    return {
        "run": paths[-1].name,
        "learning_tags": keys,
        "learning_digest": digest.hexdigest(),
        "last20": float(data["charts/episodic_return"][1][-20:].mean()),
        "logged_sps": int(rates[-1]),
        "median_phase_ms": {
            k: float(np.median(y) * 1000) for k, (_, y) in data.items() if k.startswith("timing/")
        },
    }


if __name__ == "__main__":
    runs = {
        name: summarize(name)
        for name in (
            "sfast_solo_fast",
            "hc_wall_v4_exact",
            "hc_wall_v4_fused",
            "hc_wall_v4_solo_control",
            "hc_wall_v4_solo_exact",
            "hc_wall_v4_solo_fused",
            "hc_wall_v4_solo_ablation",
        )
    }
    for reference, candidate in (
        ("hc_wall_v4_solo_control", "hc_wall_v4_exact"),
        ("hc_wall_v4_solo_control", "hc_wall_v4_solo_exact"),
        ("sfast_solo_fast", "hc_wall_v4_fused"),
        ("sfast_solo_fast", "hc_wall_v4_solo_fused"),
        ("sfast_solo_fast", "hc_wall_v4_solo_ablation"),
    ):
        if runs[reference]["learning_digest"] != runs[candidate]["learning_digest"]:
            raise ValueError(f"Learning series diverged between {reference} and {candidate}")
    print(json.dumps(runs, indent=2))
