"""Episode-held-out interval and zero-contrast controls; execute through mlq."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze_q_calibration_controls import analyze


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--bootstrap", type=int, default=20000)
    args = parser.parse_args()
    path = args.directory / "sale_mechanisms.npz"
    metadata = json.loads((args.directory / "sale_mechanisms.json").read_text())
    data = np.load(path)
    episodes = data["counterfactual_source_episode_ids"]
    labels = np.unique(episodes)
    counts = np.random.default_rng(1).multinomial(
        len(labels), np.full(len(labels), 1 / len(labels)), size=args.bootstrap
    )
    result = {
        "seed": 1,
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "mechanism_audit_sha256": metadata["audit_sha256"],
        "array_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "control_implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "shared_control_implementation_sha256": hashlib.sha256(Path(analyze.__code__.co_filename).read_bytes()).hexdigest(),
        "bootstrap_draws": args.bootstrap,
        "limitations": [
            "Constant variance is fitted on other source episodes; this is a diagnostic, not a new critic.",
            "Gaussian scores condition on estimated continuation variances and finite-horizon means.",
            "Episode bootstrap preserves all directions and radii from the same source episode.",
            "A good combined interval can be supplied mostly by continuation noise and need not validate critic uncertainty.",
        ],
        "horizons": {},
    }
    for index, horizon in enumerate(metadata["counterfactual_calibration"]["horizons"]):
        row = result["horizons"][str(horizon)] = {}
        for quantity in ("contrast", "slope", "curvature"):
            prediction = data[f"counterfactual_{quantity}_prediction"]
            se = data[f"counterfactual_{quantity}_head_se"]
            replicates = data[f"counterfactual_physics_normalized_returns_{quantity}"][:, index]
            entry = row[quantity] = analyze(prediction, se, replicates, episodes, counts)
            measured = replicates.mean(0)
            difference = (prediction - measured) ** 2 - measured ** 2
            cluster_mean = np.array([np.nanmean(difference[episodes == label]) for label in labels])
            entry["mse_minus_zero_prediction"] = float(cluster_mean.mean())
            entry["episode_bootstrap95_mse_minus_zero_prediction"] = np.quantile(
                counts @ cluster_mean / len(labels), [0.025, 0.975]
            ).tolist()
    target = args.directory / "sale_calibration_controls.json"
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"output": str(target), "h512": result["horizons"]["512"]}))


if __name__ == "__main__":
    main()
