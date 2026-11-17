"""Compare learned v5/v6 scalar gates on identical CUDA quadrature via mlq."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from cleanrl.shared.runtime import configure_runtime


def scalar_gate(g, coefficients, frequencies):
    """Analytic value and raw-g derivatives, including cap and sigmoid chains."""
    t = torch.tanh(g / 4)
    dt = (1 - t.square()) / 4
    ddt = -t * (1 - t.square()) / 8
    phase = (t[:, None, None] + 1) * frequencies
    cosine, sine = phase.cos(), phase.sin()
    correction = (coefficients[None] * cosine).sum(-1)
    correction_t = -(coefficients[None] * frequencies * sine).sum(-1)
    correction_tt = -(coefficients[None] * frequencies.square() * cosine).sum(-1)
    correction_g = correction_t * dt[:, None]
    correction_gg = correction_tt * dt[:, None].square() + correction_t * ddt[:, None]
    cap = 4 * t[:, None] + correction
    cap_g = 4 * dt[:, None] + correction_g
    cap_gg = 4 * ddt[:, None] + correction_gg
    sigmoid = g.sigmoid()[:, None]
    sigmoid_g = sigmoid * (1 - sigmoid)
    sigmoid_gg = sigmoid_g * (1 - 2 * sigmoid)
    return (
        cap * sigmoid,
        cap_g * sigmoid + cap * sigmoid_g,
        cap_gg * sigmoid + 2 * cap_g * sigmoid_g + cap * sigmoid_gg,
        correction * sigmoid,
        correction_g * sigmoid + correction * sigmoid_g,
        correction_gg * sigmoid + 2 * correction_g * sigmoid_g + correction * sigmoid_gg,
    )


def weighted_summary(value, weights):
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError("nonfinite scalar gate measurement")
    per_neuron_square = (weights[:, None] * value.square()).sum(0)
    return {
        "gaussian_weighted_mean": float((weights[:, None] * value).sum(0).mean()),
        "gaussian_weighted_rms": float(per_neuron_square.mean().sqrt()),
        "gaussian_weighted_neuron_rms_min": float(per_neuron_square.min().sqrt()),
        "gaussian_weighted_neuron_rms_max": float(per_neuron_square.max().sqrt()),
        "grid_max_abs": float(value.abs().max()),
    }


def stage_report(state, prefix, grid, weights, forward):
    key = prefix + ".activation."
    if key + "coefficients" in state:
        physical = state[key + "coefficients"]
        parameterization = "v5 direct physical coefficients"
    else:
        # Multiply before widening: these are the physical FP32 forward coefficients.
        physical = state[key + "spectral_weights"] * state[key + "coefficient_scale"]
        parameterization = "v6 spectral_weights * coefficient_scale"
    coefficients = physical.double()
    frequencies = state[key + "frequencies"].double()
    values = forward(grid, coefficients, frequencies)
    names = ("gate_value", "gate_slope_wrt_raw_g", "gate_curvature_wrt_raw_g",
             "correction_value", "correction_slope_wrt_raw_g", "correction_curvature_wrt_raw_g")
    energy = coefficients.square().mean(0)
    order = torch.argsort((weights[:, None] * values[2].square()).sum(0))
    curves = []
    for quantile in (.1, .5, .9):
        neuron = int(order[round((len(order) - 1) * quantile)])
        curves.append({"neuron": neuron, "curvature_rms_selection_quantile": quantile,
                       **{name: value[:, neuron].cpu().tolist() for name, value in zip(names, values)}})
    return {
        "parameterization": parameterization,
        "neurons": len(coefficients),
        "frequencies": frequencies.cpu().tolist(),
        "physical_coefficients": coefficients.cpu().tolist(),
        "physical_coefficient_mean_square_by_mode": energy.cpu().tolist(),
        "physical_highest_harmonic": int(round(float(frequencies[-1] * 2 / torch.pi))),
        "physical_highest_mode_mean_square": float(energy[-1]),
        "physical_highest_mode_energy_fraction": float(energy[-1] / energy.sum()) if bool(energy.sum() > 0) else None,
        **{name: weighted_summary(value, weights) for name, value in zip(names, values)},
        "representative_curves": curves,
    }


def snapshots(run):
    paths = sorted(run.glob("diagnostic_update_*.pt"), key=lambda p: int(p.stem.rsplit("_", 1)[-1]))
    if (run / "checkpoint.pt").exists():
        paths.append(run / "checkpoint.pt")
    if not paths:
        raise FileNotFoundError(f"No saved snapshots in {run}")
    return paths


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v5-run", type=Path, required=True)
    parser.add_argument("--v6-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; submit this audit through mlq")
    grid = torch.linspace(-8, 8, 1025, device="cuda", dtype=torch.float64)
    weights = (-grid.square() / 2).exp()
    weights /= weights.sum()
    forward = torch.compile(scalar_gate, fullgraph=True, options={"triton.cudagraphs": False})
    frequencies = (2 * torch.arange(6, device="cuda") + 1).float() * (torch.pi / 2)
    baseline = forward(grid, torch.zeros((1, 6), device="cuda", dtype=torch.float64), frequencies.double())
    torch.testing.assert_close(torch.stack([baseline[0][512, 0], baseline[1][512, 0], baseline[2][512, 0]]),
                               torch.tensor([0, .5, .5], device="cuda", dtype=torch.float64), atol=1e-12, rtol=1e-12)
    names = ("gate_value", "gate_slope_wrt_raw_g", "gate_curvature_wrt_raw_g",
             "correction_value", "correction_slope_wrt_raw_g", "correction_curvature_wrt_raw_g")
    report = {
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "qualification": "Identical raw-g quadrature isolates learned scalar shape from visited inputs and surrounding weights; it is not a policy Fisher measurement or evidence of return causality.",
        "quadrature": {"grid": grid.cpu().tolist(), "weights": weights.cpu().tolist(),
                       "description": "1025 equally spaced raw gate preactivations on [-8,8], normalized N(0,1) density weights; all neurons weighted equally; FP64 analytic evaluation of saved physical FP32 coefficients/frequencies"},
        "baseline_zero_coefficients": {
            **{name: weighted_summary(value, weights) for name, value in zip(names, baseline)},
            "curves": {name: value[:, 0].cpu().tolist() for name, value in zip(names, baseline)},
        },
        "runs": {},
    }
    for label, run in (("v5", args.v5_run), ("v6", args.v6_run)):
        rows = []
        for path in snapshots(run):
            saved = torch.load(path, map_location="cuda", weights_only=False)
            state = saved["model"] if "model" in saved else saved["agent"]
            row = {"path": str(path), "step": int(saved["global_step"]),
                   "snapshot_semantics": "final" if path.name == "checkpoint.pt" else "post-update",
                   "stages": {stage: stage_report(state, f"actor.{stage}.0", grid, weights, forward)
                              for stage in ("first", "second")}}
            rows.append(row)
            print(json.dumps({"run": label, "step": row["step"],
                              "curvature_rms": {s: r["gate_curvature_wrt_raw_g"]["gaussian_weighted_rms"]
                                                for s, r in row["stages"].items()}}), flush=True)
        report["runs"][label] = {"directory": str(run), "snapshots": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(args.out)}), flush=True)


if __name__ == "__main__":
    main()
