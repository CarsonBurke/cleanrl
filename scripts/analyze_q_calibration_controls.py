"""Episode-cluster controls for the frozen legacy physics audit; queue via mlq."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from scipy.stats import t


def interval(values):
    return np.quantile(values, [0.025, 0.975]).tolist()


def gradient_trace(gradients, counts):
    gram = gradients @ gradients.T
    n = counts.sum(1)
    norm_sum = counts @ np.diag(gram)
    mean_norm = np.einsum("bi,ij,bj->b", counts, gram, counts) / n
    return (norm_sum-mean_norm)/(n-1)


def analyze(prediction, se, replicates, episodes, counts):
    measured = replicates.mean(0)
    mc_var = replicates.var(0, ddof=1)/len(replicates)
    error = prediction-measured
    labels = np.unique(episodes)
    valid = np.isfinite(prediction+se+measured+mc_var)
    episode_residual = np.array([np.nanmean(np.where(valid[episodes == label],
                                error[episodes == label]**2-mc_var[episodes == label]-se[episodes == label]**2,
                                np.nan)) for label in labels])
    boot = counts @ episode_residual/len(labels)
    crossfit_variance = np.empty_like(error)
    for label in labels:
        train = valid & (episodes[:, None] != label)
        # A scalar moment calibration uses all OTHER episodes, never the scored one.
        variance = max(0., float(np.mean((error**2-mc_var)[train])))
        crossfit_variance[episodes == label] = variance
    models = {}
    for name, variance in (("conditional_head", se**2), ("episode_crossfit_constant", crossfit_variance),
                           ("mc_noise_only", np.zeros_like(se))):
        total = np.maximum(variance+mc_var, 1e-30)
        z = np.abs(error)/np.sqrt(total)
        nll = .5*(np.log(2*np.pi*total)+error**2/total)
        models[name] = {
            "gaussian_predictive_nll": float(nll[valid].mean()),
            "normal90_combined_coverage": float(np.mean(z[valid] <= 1.6448536269514722)),
            "t_mc_df90_sensitivity_coverage": float(np.mean(z[valid] <= t.ppf(.95, len(replicates)-1))),
            "mean_head_variance": float(variance[valid].mean()),
            "mean_combined_90_halfwidth": float((1.6448536269514722*np.sqrt(total))[valid].mean()),
        }
    predicted_episode_variance = np.array([(se[episodes == label]**2).sum() for label in labels])
    return {
        "queries": int(valid.sum()), "source_episodes": len(labels), "mc_replicates": len(replicates),
        "point_prediction_mse": float((error**2)[valid].mean()),
        "zero_contrast_prediction_mse": float((measured**2)[valid].mean()),
        "mean_continuation_mc_variance": float(mc_var[valid].mean()),
        "mc_fraction_of_observed_squared_error": float(mc_var[valid].mean()/(error**2)[valid].mean()),
        "mean_debiased_error_minus_predicted_variance": float(episode_residual.mean()),
        "episode_bootstrap95_debiased_error_minus_predicted_variance": interval(boot),
        "largest_source_episode_variance_fraction": float(predicted_episode_variance.max()/predicted_episode_variance.sum()),
        "largest_variance_source_episode": int(labels[predicted_episode_variance.argmax()]),
        "interval_controls": models,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("benchmarks/q_sale_v7/legacy_verified"))
    parser.add_argument("--bootstrap", type=int, default=20000)
    args = parser.parse_args()
    data = np.load(args.directory/"legacy_mechanism_arrays.npz")
    episodes = data["source_episode_ids"]
    labels = np.unique(episodes)
    rng = np.random.default_rng(1)
    counts = rng.multinomial(len(labels), np.ones(len(labels))/len(labels), size=args.bootstrap)
    result = {"seed": 1, "source_episode_clusters": len(labels), "bootstrap_draws": args.bootstrap,
              "limitations": [
                  "Constant widths are fitted on other source episodes; this is a diagnostic baseline, not a new critic.",
                  "Gaussian predictive scores condition on estimated continuation MC variances; they are not exact likelihoods of infinite-horizon Q.",
                  "The t sensitivity is conservative when head variance is known; it is not a claim of exact combined degrees of freedom.",
                  "Episode-gradient variance includes occupancy and return noise; it is not fixed-state action-noise variance.",
              ], "horizons": {}}
    for horizon in (32, 128, 512):
        result["horizons"][str(horizon)] = {}
        for quantity in ("contrast", "slope", "curvature"):
            result["horizons"][str(horizon)][quantity] = analyze(
                data[f"{quantity}_mean"], data[f"{quantity}_se"],
                data[f"physics_normalized_returns_h{horizon}_{quantity}"], episodes, counts)
    reference = data["episode_gradients_fresh_gae_score"].astype(np.float64)
    actual = data["episode_gradients_actual_cv"].astype(np.float64)
    variance_ratio = gradient_trace(actual, counts)/gradient_trace(reference, counts)
    result["gradient_episode_variance_ratio95"] = interval(variance_ratio)
    result["gradient_relative_mean_difference"] = float(
        np.linalg.norm(actual.mean(0)-reference.mean(0))/np.linalg.norm(reference.mean(0)))
    target = args.directory/"legacy_calibration_controls.json"
    target.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({"output": str(target), "gradient_variance_ratio95": result["gradient_episode_variance_ratio95"],
                      "h512": result["horizons"]["512"]}, separators=(",", ":")))


if __name__ == "__main__":
    main()
