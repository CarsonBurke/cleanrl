"""Compile a PPO actor into a small atlas of exact local tangent controllers.

No optimizer, regression, return fitting, or policy training is used. Farthest
point coverage selects reference states from a frozen PPO training rollout;
automatic differentiation writes the exact local input-to-mode linear map.
This is a PPO-derived approximation, not a from-scratch locomotion policy.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from analysis.weight_space import core, edits
from analysis.weight_programming_sol61.events import log_evaluation


class AtlasActor(torch.nn.Module):
    def __init__(self, centers, logits, jacobian, log_concentration, metric, *, blend=1):
        super().__init__()
        for key, value in locals().copy().items():
            if isinstance(value, torch.Tensor):
                self.register_buffer(key, value)
        self.blend = blend

    def forward(self, x):
        differences = x[:, None, :] - self.centers[None, :, :]
        distance = (differences.square() * self.metric).sum(-1)
        if self.blend == 1:
            index = distance.argmin(-1)
            delta = x - self.centers[index]
            d = self.logits[index] + torch.einsum("bai,bi->ba", self.jacobian[index], delta)
            logk = self.log_concentration[index]
        else:
            selected_distance, index = distance.topk(self.blend, dim=-1, largest=False)
            delta = x[:, None, :] - self.centers[index]
            local = self.logits[index] + torch.einsum("bkai,bki->bka", self.jacobian[index], delta)
            # Compact interpolation uses only the nearest cells; bandwidth is
            # their geometric spacing, not an environment-optimized scalar.
            weight = (-selected_distance / selected_distance[:, -1:].clamp_min(1e-12)).softmax(-1)
            d = (weight[..., None] * local).sum(1)
            logk = (weight[..., None] * self.log_concentration[index]).sum(1)
        fraction = d.sigmoid()
        k = logk.exp()
        excess = torch.cat((k * fraction, k * (1 - fraction)), -1)
        return excess + torch.log(-torch.expm1(-excess))


def load_atlas(path):
    saved = torch.load(path, map_location=core.DEVICE, weights_only=False)
    return AtlasActor(**saved["actor"], blend=saved["blend"]).eval()


def compile_atlas(ckpt, count, metric_kind="isotropic", blend=1, startup=False):
    agent = core.build_agent(ckpt.model)
    all_states = edits.fit_states(core.DEVICE)
    selection = torch.randperm(len(all_states), generator=torch.Generator().manual_seed(1))[:2048]
    states = all_states[selection.to(core.DEVICE)].contiguous()
    if startup:
        trace_path = core.REPO / "benchmarks/weight_programming_sol61/baseline_1_mode.npz"
        trace = np.load(trace_path)["obs"]
        states = torch.as_tensor(np.concatenate((trace[:, :40].reshape(-1, 17),
                                trace[0, 40:400])), device=core.DEVICE)
    def chart(x):
        a, b = F.softplus(agent.actor(x)).chunk(2, -1)
        return a.log() - b.log()
    # Probe derivatives only at preselected states, independently of reward.
    derivative_samples = torch.func.vmap(torch.func.jacrev(chart))(states[::16])
    metric = (derivative_samples.square().mean((0, 1)) if metric_kind == "sensitivity"
              else torch.ones(17, device=core.DEVICE))
    metric = metric / metric.mean()
    indices = [0]
    distances = torch.full((len(states),), torch.inf, device=core.DEVICE)
    for _ in range(count - 1):
        new_distance = ((states - states[indices[-1]]).square() * metric).sum(-1)
        distances = torch.minimum(distances, new_distance)
        indices.append(int(distances.argmax()))
    centers = states[indices]
    with torch.no_grad():
        alpha, beta = F.softplus(agent.actor(centers)).chunk(2, -1)
        logits = alpha.log() - beta.log()
        logk = (alpha + beta).log()
    jacobian = torch.func.vmap(torch.func.jacrev(chart))(centers).detach()
    return AtlasActor(centers, logits, jacobian, logk, metric, blend=blend).eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--counts", nargs="+", type=int, default=[16, 32, 64])
    p.add_argument("--metric", default="isotropic", choices=["isotropic", "sensitivity"])
    p.add_argument("--blend", type=int, default=1)
    p.add_argument("--episodes", type=int, default=16)
    p.add_argument("--seed", type=int, default=610000)
    p.add_argument("--modes", default="mode")
    p.add_argument("--startup", action="store_true")
    args = p.parse_args()
    core.configure()
    torch.set_num_threads(1)
    ckpt = core.load_control()
    report = {"base": str(ckpt.path), "sha256": ckpt.file_sha256, "seed": args.seed,
              "episodes": args.episodes, "code_sha256": core.sha256(__file__), "arms": {}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for count in args.counts:
        start = time.perf_counter()
        actor = compile_atlas(ckpt, count, args.metric, args.blend, args.startup)
        compile_seconds = time.perf_counter() - start
        spec = f"atlas{count}_{args.metric}_blend{args.blend}" + ("_startup" if args.startup else "")
        parameters = sum(value.numel() for value in actor.buffers())
        entries = report["arms"][spec] = {"manifest": {"actor_scalars": parameters,
                    "affine_flops": count * (17 * 3 + 16) + args.blend * 6 * 17 * 2,
                    "changed_scalars": parameters, "added_parameters": {}},
                    "compile_seconds": compile_seconds, "modes": {}}
        path = args.output.parent / "weights" / f"{spec}.pt"
        path.parent.mkdir(exist_ok=True)
        torch.save({"actor": actor.state_dict(), "blend": args.blend,
                    "base_checkpoint": str(ckpt.path), "base_sha256": ckpt.file_sha256,
                    "observation_norm": {"means": ckpt.obs_means, "variances": ckpt.obs_variances},
                    "source": ("benchmarks/weight_programming_sol61/baseline_1_mode.npz" if args.startup else edits.FIT_SNAPSHOT),
                    "source_seed": 610000 if args.startup else None,
                    "method": "exact input Jacobian tangent atlas; no optimization"}, path)
        entries["checkpoint"] = str(path)
        agent = SimpleNamespace(actor=actor, action_low=torch.full((6,), -1., device=core.DEVICE),
                                action_scale=torch.full((6,), 2., device=core.DEVICE))
        for mode in args.modes.split(","):
            start = time.perf_counter()
            with torch.no_grad():
                result = core.rollout(agent, ckpt, episodes=args.episodes, mode=mode, seed=args.seed, env_threads=2)
            elapsed = time.perf_counter() - start
            entry = {key: core.summarize(value) for key, value in result.items()}
            entry.update(seconds=elapsed, returns=result["return"].tolist(),
                         fails=int((result["return"] < 5000).sum()))
            entries["modes"][mode] = entry
            core.write_json(args.output, report)
            log_evaluation(args.output, report, spec, mode, entry)
            print(json.dumps({"program": spec, "compile_seconds": compile_seconds, "parameters": parameters,
                              "mode": mode, "seconds": elapsed, "return": entry["return"]}), flush=True)


if __name__ == "__main__":
    main()
