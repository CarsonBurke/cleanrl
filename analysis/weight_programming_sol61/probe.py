"""Direct, interpretable edits to a PPO actor; no gradients or reward fitting.

The velocity lens changes the controller's apparent mechanical clock: slowing
joint velocity inputs should defer braking and increase stride excursion. Each
lens is compiled into the two first-stage input matrices, so inference is unchanged.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from analysis.weight_space import core, edits
from analysis.weight_programming_sol61.events import log_evaluation


def program(spec, base, ckpt=None):
    """Semicolon-separated, human-chosen physical interventions, compiled to weights."""
    def mutate(state):
        for term in spec.split(";"):
            if term == "control":
                continue
            name, value = term.split("=")
            value = float(value)
            if name == "pump":
                state["actor.program_pump"] = torch.tensor(value)
                state["actor.program_velocity_scale"] = torch.as_tensor(
                    np.sqrt(ckpt.obs_variances[:, 11:17] + 1e-8).mean(0), dtype=torch.float32)
                state["actor.program_velocity_mean"] = torch.as_tensor(
                    ckpt.obs_means[:, 11:17].mean(0), dtype=torch.float32)
            elif name == "concentration":
                state["actor.program_concentration"] = torch.tensor(value)
            elif name == "ratio":
                state["actor.program_ratio"] = torch.tensor(value)
            elif name in ("lead", "leglead", "bodylead"):
                pairs = [(0, 9), (1, 10)] + list(zip(range(2, 8), range(11, 17)))
                if name == "leglead":
                    pairs = pairs[2:]
                elif name == "bodylead":
                    pairs = pairs[:2]
                sigma = np.sqrt(ckpt.obs_variances + 1e-8).mean(0)
                mu = ckpt.obs_means.mean(0)
                for branch in ("gate", "up"):
                    key = f"actor.first.0.{branch}"
                    old = state[key + ".weight"].clone()
                    state.setdefault(key + ".bias", torch.zeros(43))
                    for position, velocity in pairs:
                        state[key + ".weight"][:, velocity] += old[:, position] * (value * sigma[velocity] / sigma[position])
                        state[key + ".bias"] += old[:, position] * (value * mu[velocity] / sigma[position])
            elif name.endswith("offset"):
                index = {"vxoffset": 8, "pitchoffset": 1, "heightoffset": 0}[name]
                scale = float(np.sqrt(ckpt.obs_variances[:, index] + 1e-8).mean())
                for branch in ("gate", "up"):
                    key = f"actor.first.0.{branch}"
                    state.setdefault(key + ".bias", torch.zeros(43))
                    state[key + ".bias"] += state[key + ".weight"][:, index] * (value / scale)
            elif name in ("clock", "vx", "pitch", "vz", "rootrate"):
                indices = {"clock": list(range(11, 17)), "vx": [8], "pitch": [1],
                           "vz": [9], "rootrate": [10]}[name]
                for branch in ("gate", "up"):
                    state[f"actor.first.0.{branch}.weight"][:, indices] *= value
            elif name.startswith("jclock"):
                index = 11 + int(name[6:])
                for branch in ("gate", "up"):
                    state[f"actor.first.0.{branch}.weight"][:, index] *= value
            elif name == "zscale":
                state["actor.readout_gain"] *= value
            elif name == "dgain":
                edits.edit_head(state, lambda m: torch.cat((m[:6] * value, m[6:])))
            elif name.startswith("bias"):
                joint = int(name[4:])
                def shift(m):
                    m[joint, -1] += value
                    return m
                edits.edit_head(state, shift)
            else:
                raise ValueError(name)
    model = {key: value.clone() for key, value in base.items()}
    mutate(model)
    manifest = core.diff_manifest(base, model)
    added = {key: int(value.numel()) for key, value in model.items() if key not in base}
    manifest["added_parameters"] = added
    manifest["changed_scalars"] += sum(added.values())
    bias_adds = sum(count for key, count in added.items() if key.endswith(".bias"))
    manifest["affine_flops"] = (26476 + bias_adds + 64 * ("actor.program_ratio" in model)
                                + 12 * ("actor.program_concentration" in model)
                                + 36 * ("actor.program_pump" in model))
    return core.Edit(spec, model, spec, manifest)


class SphericalResidualActor(core.control.ResidualMLP):
    """Move along the spherical arc between learned posture and correction fields."""

    def forward(self, x):
        h = F.normalize(self.first(x), p=2, dim=-1)
        branch = F.normalize(self.second(8.0 * h), p=2, dim=-1)
        feature = 8.0 * F.normalize(h + self.program_ratio * branch, p=2, dim=-1)
        z = self.readout_gain * self.head(feature)
        if hasattr(self, "program_pump"):
            a, b = F.softplus(z).chunk(2, -1)
            velocity = x[:, 11:17] * self.program_velocity_scale + self.program_velocity_mean
            d = a.log() - b.log() + self.program_pump * velocity
            fraction = d.sigmoid()
            excess = torch.cat(((a + b) * fraction, (a + b) * (1 - fraction)), -1)
            z = excess + torch.log(-torch.expm1(-excess))
        if hasattr(self, "program_concentration"):
            excess = self.program_concentration * F.softplus(z)
            return excess + torch.log(-torch.expm1(-excess))
        return z


def build_agent(state):
    agent = core.control.Agent(core.fake_envs()).to(core.DEVICE)
    if any(key.startswith("actor.program_") for key in state):
        agent.actor.__class__ = SphericalResidualActor
        if "actor.program_ratio" in state:
            agent.actor.register_buffer("program_ratio", state["actor.program_ratio"].to(core.DEVICE))
        else:
            agent.actor.program_ratio = 1.0
        if "actor.program_concentration" in state:
            agent.actor.register_buffer("program_concentration", state["actor.program_concentration"].to(core.DEVICE))
        for key in ("program_pump", "program_velocity_scale", "program_velocity_mean"):
            if "actor." + key in state:
                agent.actor.register_buffer(key, state["actor." + key].to(core.DEVICE))
    for branch in ("gate", "up"):
        key = f"actor.first.0.{branch}.bias"
        if key in state:
            getattr(agent.actor.first[0], branch).bias = torch.nn.Parameter(state[key].to(core.DEVICE))
    agent.load_state_dict(state)
    return agent.eval()


def save_program(edit, ckpt, directory):
    """Trainer-format weights plus the exact executable source and dependency versions."""
    import gymnasium
    import mujoco
    path = core.save_edit(edit, ckpt, directory)
    raw = torch.load(path, map_location="cpu", weights_only=False)
    sources = [Path(__file__), Path(core.__file__), Path(edits.__file__), Path(core.control.__file__)]
    raw["program_sources"] = {str(source.relative_to(core.REPO)): {
        "sha256": core.sha256(source), "source": source.read_text()} for source in sources}
    raw["program_dependencies"] = {"torch": torch.__version__, "numpy": np.__version__,
                                   "gymnasium": gymnasium.__version__, "mujoco": mujoco.__version__}
    raw["program_loader"] = "analysis.weight_programming_sol61.probe.build_agent(raw['model'])"
    torch.save(raw, path)
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--programs", nargs="+", default=["control"])
    p.add_argument("--modes", default="mode")
    p.add_argument("--episodes", type=int, default=16)
    p.add_argument("--seed", type=int, default=610000)
    p.add_argument("--record", action="store_true")
    p.add_argument("--save", action="store_true")
    p.add_argument("--checkpoint", type=Path, default=core.CONTROL_FINAL)
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control() if args.checkpoint == core.CONTROL_FINAL else core.load_checkpoint(args.checkpoint)
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__), "arms": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for spec in args.programs:
        edit = program(spec, ckpt.model, ckpt)
        agent = build_agent(edit.model)
        entries = report["arms"][spec] = {"manifest": edit.manifest, "modes": {}}
        if args.save:
            entries["checkpoint"] = str(save_program(edit, ckpt, args.output.parent / "weights"))
        for mode in args.modes.split(","):
            start = time.perf_counter()
            result = core.rollout(agent, ckpt, episodes=args.episodes, mode=mode,
                                  seed=args.seed, record=args.record, env_threads=2)
            elapsed = time.perf_counter() - start
            logs = result.pop("log", None)
            entry = {key: core.summarize(value) for key, value in result.items()}
            entry.update(seconds=elapsed, returns=result["return"].tolist(),
                         fails=int((result["return"] < 5000).sum()))
            if logs:
                trace = args.output.with_name(args.output.stem + f"_{len(report['arms'])}_{mode}.npz")
                np.savez_compressed(trace, **logs)
                entry["trace"] = str(trace)
                entry["state_mean"] = logs["raw_obs"].mean((0, 1)).tolist()
                entry["action_mean"] = logs["action"].mean((0, 1)).tolist()
            entries["modes"][mode] = entry
            print(json.dumps({"program": spec, "mode": mode, "seconds": elapsed,
                              "return": entry["return"], "fails": entry["fails"]}), flush=True)
            core.write_json(args.output, report)
            log_evaluation(args.output, report, spec, mode, entry)


if __name__ == "__main__":
    main()
