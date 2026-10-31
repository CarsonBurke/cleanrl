"""Measure activation bias on the frozen 8M SepClip control's own rollout batches.

Checks whether the premise of Peng, Zheng & Liu (2026) holds before crediting or
blaming Eq. 9: the signed bias, the energy Eq. 9 removes against the i.i.d. width
floor 1/m, neuron-mean spread and gate/up correlation. Sharpness is reported three
ways: unshifted, at the fixed batch-mean b that Eq. 7 covers, and under the per-sample
Eq. 9 projection, which the paper's proofs do not cover and which can only lower it,
so only the gap is informative. Weights must be uncentered control weights. Initial
weights have no batch of their own, so they use the first snapshot's observations.

    python scripts/audit_sepclip_activation_bias.py RUN_DIR OUTPUT_JSON
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cleanrl.shared.host_actor import situ_glu


def correlation(left, right):
    left, right = left - left.mean(0), right - right.mean(0)
    return (left * right).sum(0) / (left.norm(dim=0) * right.norm(dim=0)).clamp_min(1e-12)


def linear(model, name, x):
    return x @ model[f"{name}.weight"].T


def stage_report(model, prefix, x):
    gate, up = linear(model, f"{prefix}.gate", x), linear(model, f"{prefix}.up", x)
    activation = situ_glu(gate, up)
    hidden = activation.shape[1]
    sample_mean = activation.mean(dim=1)
    neuron_mean = activation.mean(dim=0)
    second_moment = activation.T @ activation / activation.shape[0]
    projector = torch.eye(hidden, device=x.device) - 1.0 / hidden
    eigenvalues, eigenvectors = torch.linalg.eigh(second_moment)
    ones = torch.ones(hidden, device=x.device) / hidden ** 0.5
    centered = torch.linalg.eigvalsh(projector @ second_moment @ projector)[-1]
    fixed = activation - sample_mean.mean()
    fixed_shift = torch.linalg.eigvalsh(fixed.T @ fixed / fixed.shape[0])[-1]
    gate_up = correlation(gate, up)
    return {
        "bias": sample_mean.mean().item(),
        "activation_rms": activation.square().mean().sqrt().item(),
        "bias_over_rms": (sample_mean.mean() / activation.square().mean().sqrt()).item(),
        "removed_energy": (sample_mean.square().mean() / activation.square().mean()).item(),
        "iid_energy_floor": 1.0 / hidden,
        "neuron_mean_rms": neuron_mean.square().mean().sqrt().item(),
        "neuron_mean_positive_fraction": (neuron_mean > 0).float().mean().item(),
        "gate_up_correlation_mean": gate_up.mean().item(),
        "gate_up_correlation_abs_mean": gate_up.abs().mean().item(),
        "down_sharpness": eigenvalues[-1].item(),
        "down_sharpness_fixed_shift": fixed_shift.item(),
        "down_sharpness_centered": centered.item(),
        "top_eigenvector_ones_cosine": (eigenvectors[:, -1] @ ones).abs().item(),
        "input_mean": x.mean().item(),
    }


def trunk_report(model, name, observations):
    prefix = f"{name}.first.0"
    first = stage_report(model, prefix, observations)
    activation = situ_glu(linear(model, f"{prefix}.gate", observations), linear(model, f"{prefix}.up", observations))
    h = torch.nn.functional.normalize(linear(model, f"{prefix}.down", activation), dim=-1)
    return {"first": first, "second": stage_report(model, f"{name}.second.0", 8.0 * h)}


def main():
    run, output = Path(sys.argv[1]), Path(sys.argv[2])
    device = torch.device("cuda")
    snapshots = sorted(run.glob("diagnostic_snapshot_*.pt"), key=lambda path: int(path.stem.rsplit("_", 1)[1]))
    if not snapshots:
        raise FileNotFoundError(f"no diagnostic snapshots in {run}")
    results = {"run": str(run)}
    observations = None
    for path in snapshots:
        snapshot = torch.load(path, map_location=device, weights_only=False)
        batch = snapshot["batch"]["obs"].flatten(0, -2).float()
        if observations is None:
            observations = batch
            initial = torch.load(run / "initial_checkpoint.pt", map_location=device, weights_only=False)
            results["initial"] = {name: trunk_report(initial["model"], name, batch) for name in ("actor", "critic")}
        results[str(snapshot["global_step"])] = {name: trunk_report(snapshot["model"], name, batch)
                                                 for name in ("actor", "critic")}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {output}")


if __name__ == "__main__":
    with torch.no_grad():
        main()
