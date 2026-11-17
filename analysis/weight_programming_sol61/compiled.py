"""Compile the frozen SepClip actor by reassociating two matrix products.

The first SiTU activation has 43 coordinates. Precompose the next gate/up
weights with first.down, and consume those 43 coordinates directly. This removes
1,806 weights without approximating the real-arithmetic policy. FP32 matmul
reassociation changes rounding, so closed-loop trajectories need not coincide.
No training, regression, gradient calculation, or reward fitting is performed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


FORMAT = "sepclip_latent_compiler_v1"


def situ(gate, up):
    return (4.0 * torch.tanh(gate / 4.0) * torch.sigmoid(gate)) * (25.0 * torch.tanh(up / 25.0))


def scale_concentration(logits, concentration):
    """Scale both Beta excess parameters; their ratio, hence mode, is preserved."""
    if concentration == 1.0:
        return logits
    excess = concentration * F.softplus(logits)
    return excess + torch.log(-torch.expm1(-excess))


class CompiledActor(torch.nn.Module):
    def __init__(self, weights, concentration=1.0):
        super().__init__()
        if not math.isfinite(concentration) or concentration <= 0:
            raise ValueError("concentration must be finite and positive")
        self.concentration = float(concentration)
        for name, value in weights.items():
            self.register_buffer(name, value.detach().clone())

    def forward(self, x):
        latent = situ(F.linear(x, self.first_gate), F.linear(x, self.first_up))
        raw = F.linear(latent, self.first_down)
        denominator = torch.linalg.vector_norm(raw, dim=-1, keepdim=True).clamp_min(1e-12)
        h = raw / denominator
        second_input = 8.0 * (latent / denominator)
        branch = F.linear(situ(F.linear(second_input, self.second_gate),
                              F.linear(second_input, self.second_up)), self.second_down)
        feature = 8.0 * F.normalize(h + F.normalize(branch, p=2, dim=-1), p=2, dim=-1)
        logits = self.readout_gain * F.linear(feature, self.head_weight, self.head_bias)
        return scale_concentration(logits, self.concentration)


class ConcentrationReference(torch.nn.Module):
    def __init__(self, actor, concentration):
        super().__init__()
        self.actor = actor
        self.concentration = concentration

    def forward(self, x):
        return scale_concentration(self.actor(x), self.concentration)


@torch.no_grad()
def compile_actor(model, *, concentration=1.0, device="cuda"):
    """Use FP64 only for the tiny offline products, then deploy FP32 weights."""
    state = {name.removeprefix("actor."): tensor.to(device)
             for name, tensor in model.items() if name.startswith("actor.")}
    names = {"first.0.gate.weight", "first.0.up.weight", "first.0.down.weight",
             "second.0.gate.weight", "second.0.up.weight", "second.0.down.weight",
             "head.0.weight", "head.0.bias", "readout_gain"}
    if state.keys() != names:
        raise ValueError("Compiler requires the unmodified, bias-free SepClip control trunk")
    down = state["first.0.down.weight"]
    weights = {"first_gate": state["first.0.gate.weight"],
               "first_up": state["first.0.up.weight"], "first_down": down,
               "second_down": state["second.0.down.weight"],
               "head_weight": state["head.0.weight"], "head_bias": state["head.0.bias"],
               "readout_gain": state["readout_gain"]}
    for branch in ("gate", "up"):
        weights[f"second_{branch}"] = (state[f"second.0.{branch}.weight"].double()
                                        @ down.double()).to(down.dtype)
    return CompiledActor(weights, concentration).eval()


def actor_manifest(actor):
    weights = actor.state_dict()
    scalars = sum(t.numel() for t in weights.values())
    macs = sum(t.numel() for t in weights.values() if t.ndim == 2)
    return {"actor_scalars": scalars + int(actor.concentration != 1.0),
            "tensor_scalars": scalars, "configuration_scalars": int(actor.concentration != 1.0),
            "actor_tensor_bytes": sum(t.numel() * t.element_size() for t in weights.values()),
            "dense_macs": macs, "affine_flops": 2 * macs,
            "changed_scalars": scalars, "added_parameters": {},
            "cost_scope": "Dense matrix multiply-adds only; excludes normalization, SiTU, "
                          "bias/gain, Beta conversion, sampling, and concentration activation."}


def source_snapshot():
    """Archive loaded repository Python dependencies, rather than hashes alone."""
    root = Path(__file__).resolve().parents[2]
    paths = {Path(__file__).resolve()}
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename and filename.endswith(".py"):
            path = Path(filename).resolve()
            if (path.is_relative_to(root) and path.is_file()
                    and not any(part in (".venv", "venv", "site-packages") for part in path.relative_to(root).parts)):
                paths.add(path)
    return {str(path.relative_to(root)): {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                        "source": path.read_text()}
            for path in sorted(paths)}


def save_compiled(path, actor, ckpt, *, action_low, action_scale):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    import gymnasium
    import mujoco
    payload = {"format": FORMAT, "actor": {k: v.cpu() for k, v in actor.state_dict().items()},
               "concentration": actor.concentration,
               "observation_norm": {"means": torch.as_tensor(ckpt.obs_means.copy()),
                                    "variances": torch.as_tensor(ckpt.obs_variances.copy()),
                                    "counts": torch.as_tensor(ckpt.obs_counts.copy()),
                                    "epsilon": 1e-8, "clip": 10.0,
                                    "rows": "env slot i uses checkpoint row i modulo 16"},
               "action_low": action_low.detach().cpu(), "action_scale": action_scale.detach().cpu(),
               "lineage": {"checkpoint": str(ckpt.path), "sha256": ckpt.file_sha256,
                           "global_step": ckpt.global_step,
                           "method": "second.gate/up @ first.down, FP64 offline product rounded to FP32",
                           "sources": source_snapshot(),
                           "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                                        "numpy": np.__version__, "gymnasium": gymnasium.__version__,
                                        "mujoco": mujoco.__version__, "cuda": torch.version.cuda}},
               "manifest": actor_manifest(actor)}
    torch.save(payload, path)
    return path


def load_compiled(path, *, device="cuda"):
    """Load deployable weights, frozen normalizer, action bounds, and lineage."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["format"] != FORMAT:
        raise ValueError(f"Unsupported artifact format: {saved['format']}")
    actor = CompiledActor({k: v.to(device) for k, v in saved["actor"].items()},
                          saved["concentration"]).eval()
    norm = saved["observation_norm"]
    policy = SimpleNamespace(actor=actor, action_low=saved["action_low"].to(device),
                             action_scale=saved["action_scale"].to(device),
                             obs_means=norm["means"].numpy(), obs_variances=norm["variances"].numpy(),
                             obs_counts=norm["counts"].numpy())
    return policy, saved


def normalize_observations(raw_obs, policy):
    """Standalone frozen normalization matching the evaluation protocol."""
    rows = np.arange(len(raw_obs)) % len(policy.obs_means)
    obs = (np.asarray(raw_obs, np.float64) - policy.obs_means[rows]) / np.sqrt(policy.obs_variances[rows] + 1e-8)
    return np.clip(obs, -10.0, 10.0).astype(np.float32)


@torch.no_grad()
def verify_parity(reference, compiled, states, *, logit_tolerance=1e-3, action_tolerance=1e-4):
    errors = {name: torch.zeros((), device=states.device) for name in ("logits", "mode", "mean")}
    squared = {name: value.clone() for name, value in errors.items()}
    count = 0
    for x in states.split(1024):
        expected, actual = reference(x), compiled(x)
        pairs = {"logits": (expected, actual)}
        a, b = (F.softplus(expected) + 1.0).chunk(2, -1)
        c, d = (F.softplus(actual) + 1.0).chunk(2, -1)
        pairs["mode"] = ((a - 1) / (a + b - 2).clamp_min(1e-12),
                         (c - 1) / (c + d - 2).clamp_min(1e-12))
        pairs["mean"] = (a / (a + b), c / (c + d))
        for name, (left, right) in pairs.items():
            delta = left - right
            if not torch.isfinite(delta).all():
                raise ValueError(f"Nonfinite {name} during compiler parity verification")
            errors[name] = torch.maximum(errors[name], delta.abs().max())
            squared[name] += delta.square().sum()
        count += len(x)
    result = {name: {"max_abs": float(value),
                     "rms": float((squared[name] / (count * (12 if name == "logits" else 6))).sqrt())}
              for name, value in errors.items()}
    result.update(states=count, logit_tolerance=logit_tolerance, native_action_tolerance=action_tolerance,
                  note="FP32 reassociation parity; does not imply identical chaotic closed-loop trajectories")
    if result["logits"]["max_abs"] > logit_tolerance or max(result[name]["max_abs"] for name in ("mode", "mean")) > action_tolerance:
        raise ValueError(f"Compiler parity failed: {json.dumps(result)}")
    return result


@torch.no_grad()
def actor_latency(actor, observations, *, warmup=100, iterations=1000):
    """Measure eager CUDA actor forwards; excludes environment and Beta sampling."""
    for _ in range(warmup):
        actor(observations)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    wall_start = time.perf_counter()
    start.record()
    for _ in range(iterations):
        actor(observations)
    end.record()
    end.synchronize()
    return {"cuda_interval_us_per_forward": start.elapsed_time(end) * 1000 / iterations,
            "wall_us_per_forward": (time.perf_counter() - wall_start) * 1e6 / iterations,
            "batch_size": len(observations), "warmup": warmup, "iterations": iterations,
            "scope": "Eager actor only, including launch gaps; excludes copies, normalization, "
                     "Beta conversion/sampling, and environment. Single timing interval, not end-to-end speed."}


def main():
    from analysis.weight_space import core, edits
    from analysis.weight_programming_sol61.events import log_evaluation

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--load", type=Path, help="Verify/evaluate an existing compiled artifact")
    parser.add_argument("--concentration", type=float, default=1.0)
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--seed", type=int, default=610000)
    parser.add_argument("--modes", default="sample,mean,mode")
    args = parser.parse_args()
    if args.episodes < 2:
        parser.error("At least two episodes are required to report SEM")
    modes = args.modes.split(",")
    if not set(modes) <= set(core.ACTION_MODES):
        parser.error("Unknown action mode")
    core.configure()
    torch.set_num_threads(1)
    if args.load:
        deployed, saved = load_compiled(args.load)
        ckpt = core.load_checkpoint(saved["lineage"]["checkpoint"], saved["lineage"]["sha256"])
        artifact = args.load
    else:
        ckpt = core.load_control()
        source = core.build_agent(ckpt.model)
        actor = compile_actor(ckpt.model, concentration=args.concentration)
        artifact = args.artifact or args.output.parent / "weights" / f"compiled_latent_c{args.concentration:g}.pt"
        save_compiled(artifact, actor, ckpt, action_low=source.action_low, action_scale=source.action_scale)
        deployed, saved = load_compiled(artifact)
    source = core.build_agent(ckpt.model)
    concentration = deployed.actor.concentration
    reference = ConcentrationReference(source.actor, concentration).eval()
    states = edits.fit_states(core.DEVICE)
    parity_sources = [{"path": edits.FIT_SNAPSHOT, "sha256": core.sha256(edits.FIT_SNAPSHOT)}]
    trace = core.REPO / "benchmarks/weight_programming_sol61/baseline_1_mode.npz"
    if trace.exists():
        with np.load(trace) as data:
            states = torch.cat((states, torch.as_tensor(data["obs"].reshape(-1, 17), device=core.DEVICE)))
        parity_sources.append({"path": str(trace), "sha256": core.sha256(trace)})
    parity = verify_parity(reference, deployed.actor, states)
    control_macs = sum(value.numel() for key, value in ckpt.model.items()
                       if key.startswith("actor.") and value.ndim == 2)
    control_manifest = {"actor_scalars": sum(value.numel() for key, value in ckpt.model.items() if key.startswith("actor.")),
                        "dense_macs": control_macs, "affine_flops": 2 * control_macs,
                        "changed_scalars": 0, "added_parameters": {}}
    arms = [("control", source, control_manifest)]
    if concentration != 1.0:
        reference_agent = SimpleNamespace(actor=reference, action_low=source.action_low, action_scale=source.action_scale)
        reference_manifest = {**control_manifest, "actor_scalars": control_manifest["actor_scalars"] + 1}
        arms.append((f"source_concentration={concentration:g}", reference_agent, reference_manifest))
    compiled_spec = f"compiled_latent_concentration={concentration:g}"
    arms.append((compiled_spec, deployed, actor_manifest(deployed.actor)))
    latency = {spec: actor_latency(agent.actor, states[:16]) for spec, agent, _ in arms}
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__),
              "artifact": str(artifact), "artifact_sha256": core.sha256(artifact),
              "parity": parity, "parity_sources": parity_sources, "actor_latency": latency,
              "protocol": "Same reset seeds, normalizer rows, and action rule; sample RNG resets for each arm. "
                          "Sample streams may diverge through rejection sampling. No trajectory identity is asserted.",
              "arms": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for spec, agent, manifest in arms:
        arm = report["arms"][spec] = {"manifest": manifest, "modes": {}}
        if spec == compiled_spec:
            arm["checkpoint"] = str(artifact)
        for mode in modes:
            start = time.perf_counter()
            result = core.rollout(agent, deployed, episodes=args.episodes, mode=mode, seed=args.seed, env_threads=2)
            entry = {key: core.summarize(value) for key, value in result.items()}
            entry.update(seconds=time.perf_counter() - start, returns=result["return"].tolist(),
                         fails=int((result["return"] < 5000).sum()))
            if spec != "control":
                entry["paired_vs_control"] = core.paired(result["return"], report["arms"]["control"]["modes"][mode]["returns"])
            if spec == compiled_spec and concentration != 1.0:
                reference_returns = report["arms"][f"source_concentration={concentration:g}"]["modes"][mode]["returns"]
                entry["paired_vs_same_concentration_source"] = core.paired(result["return"], reference_returns)
            arm["modes"][mode] = entry
            core.write_json(args.output, report)
            log_evaluation(args.output, report, spec, mode, entry)
            print(json.dumps({"program": spec, "mode": mode, "return": entry["return"],
                              "dense_macs": manifest["dense_macs"]}), flush=True)
    print(json.dumps({"artifact": str(artifact), "parity": parity}), flush=True)


if __name__ == "__main__":
    main()
