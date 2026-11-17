"""Final-checkpoint mechanism audit; submit through mlq, never bare-launch.

This reads the two trained policies, gathers diagnostic on-policy states and
measures interventions/local sensitivities. It does not reconstruct historical
PPO updates or Adam steps, or evaluate a new training ablation.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym
import numpy as np
import torch
from torch.func import functional_call, jacrev, vmap
from torch.nn import functional as F
from torch.distributions import Beta, kl_divergence

from scripts._runs import find_runs, latest_per_variant
from cleanrl.weight_aware import ppo_continuous_action_sepclip_weight_inputs_v1 as model


GROUPS = ("first", "second", "head", "readout_gain", "weight_reader")


def group_name(name):
    return name.split(".")[0]


def stats(value):
    value = value.detach().double().flatten()
    if not torch.isfinite(value).all():
        raise FloatingPointError("nonfinite diagnostic")
    q = torch.quantile(value, torch.tensor([0., .05, .5, .95, 1.], device=value.device, dtype=value.dtype))
    return {"mean": float(value.mean()), "rms": float(value.square().mean().sqrt()),
            "min": float(q[0]), "p05": float(q[1]), "median": float(q[2]),
            "p95": float(q[3]), "max": float(q[4])}


def cosine(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(F.cosine_similarity(a, b, dim=0, eps=1e-30))


def agent_spaces():
    return SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float32),
        single_action_space=gym.spaces.Box(-1., 1., (6,), np.float32),
    )


def initial_agent():
    torch.manual_seed(1)
    agent = model.Agent(agent_spaces(), weight_input_mode="attached").cuda().eval()
    normalize = torch.compile(agent.normalize_matrices, fullgraph=True,
                              options={"triton.cudagraphs": False})
    normalize()
    return agent


def latest_checkpoint(arm):
    runs = latest_per_variant(find_runs([Path("runs")], [f"sepclip_weight_inputs_v1_{arm}"], "HalfCheetah-v4"))
    paths = [run / "checkpoint.pt" for run in runs if (run / "checkpoint.pt").exists()]
    if len(paths) != 1:
        raise RuntimeError(f"expected one completed {arm} checkpoint, found {paths}")
    return paths[0]


@torch.no_grad()
def collect_observations(agent, checkpoint):
    """Two full 1000-step episodes per env; retain only the second's states."""
    envs = model.make_mujoco_vector_env("HalfCheetah-v4", 16, backend="native", num_threads=2)
    try:
        mirror = model.ResidualHostMirror(agent.actor, 16)
        sampler = model.make_beta_sampler(16, 6, -np.ones(6, np.float32), np.ones(6, np.float32))
        rng = np.random.default_rng(1)
        raw, _ = envs.reset(seed=1)
        means = checkpoint["obs_norm"]["means"]
        denominator = np.sqrt(checkpoint["obs_norm"]["variances"] + 1e-8)
        retained, returns = [], []
        for step in range(2000):
            observations = np.ascontiguousarray(np.clip((raw - means) / denominator, -10., 10.), dtype=np.float32)
            if step >= 1000:
                retained.append(observations.copy())
            _, actions = sampler(mirror(observations), rng)
            raw, _, _, _, infos = envs.step(actions)
            for info in infos.get("final_info", ()):
                if info and "episode" in info:
                    returns.append(float(info["episode"]["r"]))
        all_observations = np.stack(retained).reshape(-1, 17)
        positions = np.linspace(0, len(all_observations) - 1, 1024, dtype=np.int64)
        return torch.from_numpy(all_observations[positions].copy()).cuda(), {
            "environment": "HalfCheetah-v4", "seed": 1, "num_envs": 16,
            "env_steps": 2000, "transitions": 32000, "discarded_transitions": 16000,
            "normalization": "frozen final saved per-env means/variances; epsilon 1e-8; clip 10",
            "raw_episode_returns": returns,
            "note": "Diagnostic state gathering, not a matched training benchmark; no episode-age staggering.",
        }
    finally:
        envs.close()


def flattened(trunk, parameters=None):
    parameters = dict(trunk.named_parameters()) if parameters is None else parameters
    return torch.cat([parameters[name].reshape(-1) for name, _ in trunk.named_parameters()])


@torch.no_grad()
def sketch_audit(trunk, initial):
    final_parameters, initial_parameters = dict(trunk.named_parameters()), dict(initial.named_parameters())
    contributions = {group: torch.zeros(64, device="cuda") for group in GROUPS}
    initial_contributions = {group: torch.zeros(64, device="cuda") for group in GROUPS}
    offset, counts = 0, {group: 0 for group in GROUPS}
    for name, parameter in trunk.named_parameters():
        n, group = parameter.numel(), group_name(name)
        projection = trunk.weight_projection[:, offset:offset + n]
        contributions[group] += F.linear(parameter.flatten(), projection)
        initial_contributions[group] += F.linear(initial_parameters[name].flatten(), projection)
        counts[group] += n
        offset += n
    total = sum(contributions.values())
    initial_total = sum(initial_contributions.values())
    torch.testing.assert_close(total, F.linear(flattened(trunk), trunk.weight_projection), atol=2e-6, rtol=2e-5)
    gram = {a: {b: float(torch.dot(contributions[a].double(), contributions[b].double()))
                for b in GROUPS} for a in GROUPS}
    change_gram = {a: {b: float(torch.dot((contributions[a] - initial_contributions[a]).double(),
                                         (contributions[b] - initial_contributions[b]).double()))
                       for b in GROUPS} for a in GROUPS}
    report = {"parameters": sum(counts.values()), "projection_shape": list(trunk.weight_projection.shape),
              "total_sketch": stats(total), "initial_sketch": stats(initial_total),
              "sketch_initial_final_cosine": cosine(total, initial_total),
              "code_initial_final_cosine": cosine(F.layer_norm(total, (64,)), F.layer_norm(initial_total, (64,))),
              "sketch_change_norm": float((total - initial_total).norm()),
              "group_inner_products": gram, "group_change_inner_products": change_gram,
              "groups": {}}
    for group in GROUPS:
        report["groups"][group] = {"parameters": counts[group],
            "initial_sketch_norm": float(initial_contributions[group].norm()),
            "final_sketch_norm": float(contributions[group].norm()),
            "sketch_change_norm": float((contributions[group] - initial_contributions[group]).norm()),
            "initial_final_cosine": cosine(contributions[group], initial_contributions[group])}
    base_initial = {name: (parameter if name.startswith("weight_reader.") else initial_parameters[name])
                    for name, parameter in final_parameters.items()}
    reader_initial = {name: (initial_parameters[name] if name.startswith("weight_reader.") else parameter)
                      for name, parameter in final_parameters.items()}
    codes = {
        "current": F.layer_norm(F.linear(flattened(trunk), trunk.weight_projection), (64,)),
        "initial_all_observed": F.layer_norm(F.linear(flattened(trunk, initial_parameters), trunk.weight_projection), (64,)),
        "initial_base_observed": F.layer_norm(F.linear(flattened(trunk, base_initial), trunk.weight_projection), (64,)),
        "initial_reader_observed": F.layer_norm(F.linear(flattened(trunk, reader_initial), trunk.weight_projection), (64,)),
        "zero_code_no_modulation": torch.zeros(64, device="cuda"),
    }
    return report, codes


def beta_distribution(logits):
    alpha, beta = (F.softplus(logits.double()) + 1.).chunk(2, -1)
    return Beta(alpha, beta, validate_args=False)


@torch.no_grad()
def branch_directions(trunk, observations, modulation):
    h = F.normalize(trunk.first(observations) * (1. + modulation[0]), dim=-1)
    branch = F.normalize(trunk.second(8. * h) * (1. + modulation[1]), dim=-1)
    return h, branch, F.normalize(h + branch, dim=-1)


@torch.no_grad()
def functional_interventions(trunk, codes, observations, actor):
    modulation = {name: trunk.weight_reader(code).reshape(2, 64) for name, code in codes.items()}
    baseline = trunk.forward_with_modulation(observations, modulation["current"])
    directions = branch_directions(trunk, observations, modulation["current"])
    report = {"current_modulation": stats(modulation["current"]),
              "current_gains": stats(1. + modulation["current"]),
              "negative_gain_fraction": float(((1. + modulation["current"]) < 0).float().mean()),
              "cases": {}}
    for name, mod in modulation.items():
        output = trunk.forward_with_modulation(observations, mod)
        changed_directions = branch_directions(trunk, observations, mod)
        case = {"modulation_change_rms": float((mod - modulation["current"]).square().mean().sqrt()),
                "output_change_rms": float((output - baseline).square().mean().sqrt()),
                "branch_cosines": [stats((a * b).sum(-1)) for a, b in zip(directions, changed_directions)]}
        if actor:
            reference, changed = beta_distribution(baseline), beta_distribution(output)
            case.update({"beta_kl_current_to_intervention": stats(kl_divergence(reference, changed).sum(-1)),
                         "native_action_mean_change_rms": float((reference.mean - changed.mean).square().mean().sqrt()),
                         "native_action_std_change_rms": float((reference.stddev - changed.stddev).square().mean().sqrt())})
        else:
            case["relative_value_rms_change"] = float((output - baseline).square().mean().sqrt() / baseline.square().mean().sqrt())
        report["cases"][name] = case
    return report


def fisher_metric(logits):
    logits = logits.detach().double()
    alpha, beta = (F.softplus(logits) + 1.).chunk(2, -1)
    da, db = logits.sigmoid().chunk(2, -1)
    common = torch.polygamma(1, alpha + beta)
    return ((torch.polygamma(1, alpha) - common) * da.square(),
            -common * da * db, (torch.polygamma(1, beta) - common) * db.square())


def jacobian_inner(a, b, metric):
    a, b = a.double().flatten(2), b.double().flatten(2)
    if metric is None:
        return (a * b).sum((1, 2))
    aa, ab, bb = (value[..., None] for value in metric)
    a1, a2 = a.chunk(2, dim=1)
    b1, b2 = b.chunk(2, dim=1)
    return (aa * a1 * b1 + ab * (a1 * b2 + a2 * b1) + bb * a2 * b2).sum((1, 2))


def gradient_audit(trunk, observations, actor):
    parameters = {name: parameter.detach() for name, parameter in trunk.named_parameters()}
    original_mode = trunk.weight_input_mode
    jacobians = {}
    outputs = {}
    for mode in ("attached", "detached"):
        trunk.weight_input_mode = mode

        def output(params, observation):
            return functional_call(trunk, params, (observation.unsqueeze(0),)).squeeze(0)

        derivative = torch.compile(vmap(jacrev(output), in_dims=(None, 0)), fullgraph=True,
                                   options={"triton.cudagraphs": False})
        jacobians[mode] = {name: value.detach() for name, value in derivative(parameters, observations).items()}
        with torch.no_grad():
            outputs[mode] = trunk(observations).detach()
    trunk.weight_input_mode = original_mode
    torch.testing.assert_close(outputs["attached"], outputs["detached"], atol=0, rtol=0)
    metric = fisher_metric(outputs["attached"]) if actor else None
    sums = {name: torch.zeros(len(observations), device="cuda", dtype=torch.float64)
            for name in ("full", "direct", "extra", "direct_extra_inner")}
    groups = {group: {name: torch.zeros_like(sums[name]) for name in sums} for group in GROUPS}
    for name, full in jacobians["attached"].items():
        direct = jacobians["detached"][name]
        extra = full - direct
        pieces = {"full": jacobian_inner(full, full, metric),
                  "direct": jacobian_inner(direct, direct, metric),
                  "extra": jacobian_inner(extra, extra, metric),
                  "direct_extra_inner": jacobian_inner(direct, extra, metric)}
        for key, value in pieces.items():
            sums[key] += value
            groups[group_name(name)][key] += value
    torch.testing.assert_close(sums["full"], sums["direct"] + sums["extra"] + 2 * sums["direct_extra_inner"], atol=1e-8, rtol=1e-8)

    def reduce(values):
        direct, extra, full, cross = (values[name] for name in ("direct", "extra", "full", "direct_extra_inner"))
        return {"full_trace": stats(full), "direct_trace": stats(direct), "extra_trace": stats(extra),
                "extra_to_direct_norm": stats((extra / direct.clamp_min(1e-30)).clamp_min(0).sqrt()),
                "direct_extra_cosine": stats(cross / (direct * extra).clamp_min(1e-30).sqrt()),
                "cross_term": stats(2 * cross)}

    return {"metric": "exact Beta Fisher on logits" if actor else "Euclidean value Jacobian",
            "observations": len(observations), "total": reduce(sums),
            "groups": {group: reduce(values) for group, values in groups.items()},
            "note": "Current-checkpoint raw local sensitivity, not historical PPO gradients, Adam steps or retraction-adjusted updates."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("benchmarks/sepclip_weight_inputs_v1/mechanism_audit.json"))
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; submit this audit through mlq")
    model.configure_runtime(matmul_precision="highest", allow_tf32=False)
    agents, initials, gathered, report = {}, {}, {}, {"arms": {}}
    for arm in ("attached", "detached"):
        print(f"loading and collecting {arm}", flush=True)
        path = latest_checkpoint(arm)
        checkpoint = torch.load(path, map_location="cuda", weights_only=False)
        if checkpoint["global_step"] != 7995008:
            raise ValueError(f"incomplete training checkpoint: {path}: {checkpoint['global_step']}")
        initial = initial_agent()
        agent = initial_agent()
        agent.load_state_dict(checkpoint["agent"])
        agent.actor.weight_input_mode = agent.critic.weight_input_mode = arm
        observations, provenance = collect_observations(agent, checkpoint)
        agents[arm], initials[arm], gathered[arm] = agent, initial, observations
        report["arms"][arm] = {"checkpoint": str(path), "global_step": checkpoint["global_step"],
                               "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                               "trainer_source_sha256": hashlib.sha256(checkpoint["source"].encode()).hexdigest(),
                               "collection": provenance, "networks": {}}
    # Both trained models are measured on identical, equally mixed policy probes.
    positions = torch.linspace(0, 1023, 512, device="cuda").long()
    shared = torch.cat([gathered[arm][positions] for arm in ("attached", "detached")])
    jac_positions = torch.linspace(0, 1023, 32, device="cuda").long()
    jac_observations = torch.cat([gathered[arm][jac_positions] for arm in ("attached", "detached")])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"observations": {arm: value.cpu() for arm, value in gathered.items()},
                "shared_functional_probes": shared.cpu(), "shared_jacobian_probes": jac_observations.cpu(),
                "provenance": {arm: report["arms"][arm]["collection"] for arm in gathered}},
               args.output.with_name("diagnostic_observations.pt"))
    for arm, agent in agents.items():
        for network in ("actor", "critic"):
            print(f"auditing {arm} {network}: sketches and functional interventions", flush=True)
            trunk, initial = getattr(agent, network), getattr(initials[arm], network)
            sketch, codes = sketch_audit(trunk, initial)
            result = {"sketch": sketch, "functional": functional_interventions(trunk, codes, shared, network == "actor")}
            print(f"auditing {arm} {network}: compiled exact local Jacobians", flush=True)
            result["gradient"] = gradient_audit(trunk, jac_observations, network == "actor")
            report["arms"][arm]["networks"][network] = result
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    report["interpretation_limits"] = [
        "No matched control checkpoint exists; no historical microscopy control is substituted.",
        "Initial-code replacement can be out of distribution and does not prove information was useful in training.",
        "Attached/detached isolates the observed-parameter gradient edge, not the benefit of evolving weights versus learned static gains.",
        "The saved checkpoints lack Adam moments and rollout targets; this does not reconstruct historical PPO updates.",
    ]
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
