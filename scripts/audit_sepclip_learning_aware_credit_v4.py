"""Gaussian null-credit clipping audit; submit through mlq.

At v4 initialization, the head is zero and the self-input derivative is zero.
For a unit Normal latent and fixed 64D normalized code, its full parameter
score is [z, z**2-1] outer [code, 1]. An action-independent constant feedback
has exactly zero expected score gradient. This audits clipping BEFORE Adam;
it does not attribute the observed training deficit to clipping alone.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from cleanrl.shared.runtime import configure_runtime


def quadrature(nodes, dimensions, device):
    points, weights = np.polynomial.hermite.hermgauss(nodes)
    points = torch.as_tensor(points, device=device, dtype=torch.float64)
    weights = torch.as_tensor(weights / np.sqrt(np.pi), device=device, dtype=torch.float64)
    coordinates = torch.stack(torch.meshgrid(*([points] * dimensions), indexing="ij"), dim=-1)
    weight_grid = torch.meshgrid(*([weights] * dimensions), indexing="ij")
    joint_weights = torch.ones_like(weight_grid[0])
    for factor in weight_grid:
        joint_weights = joint_weights * factor
    return (np.sqrt(2.) * coordinates).reshape(-1, dimensions), joint_weights.flatten()


def measure(score, probabilities, advantage, credit_scale, feature_squared_norm, max_grad_norm):
    ascent = advantage * credit_scale * score
    gradient_norm = ascent.norm(dim=-1) * np.sqrt(feature_squared_norm)
    # Same epsilon and coefficient cap as clip_grad_norm_, with the exact
    # full parameter norm computed without materializing 65k x 520 gradients.
    coefficient = (max_grad_norm / (gradient_norm + 1e-6)).clamp(max=1.)
    raw_mean = (probabilities[:, None] * ascent).sum(0)
    clipped_mean = (probabilities[:, None] * ascent * coefficient[:, None]).sum(0)
    rms = (probabilities * gradient_norm.square()).sum().sqrt()
    analytic_rms = abs(advantage * credit_scale) * np.sqrt(3 * (score.shape[1] // 2) * feature_squared_norm)
    torch.testing.assert_close(raw_mean, torch.zeros_like(raw_mean), atol=2e-13, rtol=0.)
    torch.testing.assert_close(rms, rms.new_tensor(analytic_rms), atol=2e-12, rtol=2e-12)
    dimensions = score.shape[1] // 2
    return {
        "credit_scale": credit_scale,
        "weighted_clipping_fraction": float((probabilities * (coefficient < 1.)).sum()),
        "preclip_gradient_rms": float(rms),
        "analytic_preclip_gradient_rms": analytic_rms,
        "raw_ascent_row_coefficients": raw_mean.tolist(),
        "clipped_ascent_row_coefficients": clipped_mean.tolist(),
        "clipped_ascent_coefficients_original_reward_units": (clipped_mean / credit_scale).tolist(),
        "mean_log_scale_ascent_original_reward_units": float(clipped_mean[dimensions:].mean() / credit_scale),
        "expected_parameter_gradient_bias_original_reward_units": float(clipped_mean.norm() * np.sqrt(feature_squared_norm) / credit_scale),
        "note": "Rows are location followed by log-scale; loss-gradient coefficients have the opposite sign.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nodes", type=int, default=16)
    parser.add_argument("--latent-dim", type=int, default=4)
    parser.add_argument("--code-width", type=int, default=64)
    parser.add_argument("--output", type=Path,
                        default=Path("benchmarks/sepclip_learning_aware_v4/clipping_audit.json"))
    args = parser.parse_args()
    if args.nodes < 4 or args.latent_dim < 1 or args.code_width < 1:
        raise ValueError("quadrature order, latent dimension and code width must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; submit this audit through mlq")
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    samples, probabilities = quadrature(args.nodes, args.latent_dim, torch.device("cuda"))
    torch.testing.assert_close(probabilities.sum(), probabilities.new_tensor(1.), atol=2e-14, rtol=0.)
    score = torch.cat((samples, samples.square() - 1.), dim=-1)
    feature_squared_norm = args.code_width + 1  # normalized code plus head bias
    credit_scale = 1. / np.sqrt(3 * args.latent_dim * feature_squared_norm)
    report = {
        "definition": "Initial zero Gaussian head, unit Normal latents, constant feedback independent of latent; exact raw expected gradient is zero.",
        "quadrature_order_per_dimension": args.nodes,
        "quadrature_points": samples.shape[0],
        "latent_dim": args.latent_dim,
        "code_width": args.code_width,
        "feature_squared_norm": feature_squared_norm,
        "max_grad_norm": .5,
        "candidate_credit_scale": credit_scale,
        "cases": [],
        "limits": [
            "Finite Gauss-Hermite quadrature exactly integrates the raw polynomial moments here; clipped moments are numerical approximations.",
            "The normalized code is idealized as squared norm 64; LayerNorm epsilon makes the actual initial norm slightly smaller.",
            "This is a null-credit audit before Adam, not a reconstruction of learned heads or proof that clipping caused the return deficit.",
            "Original-reward-unit bias divides out the candidate scale, so improvement is not merely a change of reported units.",
        ],
    }
    for advantage in (.0486, .125, -.0486):
        original = measure(score, probabilities, advantage, 1., feature_squared_norm, .5)
        normalized = measure(score, probabilities, advantage, credit_scale, feature_squared_norm, .5)
        if advantage > 0:
            assert original["mean_log_scale_ascent_original_reward_units"] < 0.
        else:
            assert original["mean_log_scale_ascent_original_reward_units"] > 0.
        assert normalized["expected_parameter_gradient_bias_original_reward_units"] < .1 * original["expected_parameter_gradient_bias_original_reward_units"]
        report["cases"].append({"constant_advantage": advantage, "v4": original,
                                "score_normalized": normalized})
        print(f"A={advantage:+.4f}: clip={original['weighted_clipping_fraction']:.3%}; "
              f"mean log-scale ascent={original['mean_log_scale_ascent_original_reward_units']:+.6g}; "
              f"normalized clip={normalized['weighted_clipping_fraction']:.3%}; "
              f"normalized ascent={normalized['mean_log_scale_ascent_original_reward_units']:+.6g}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
