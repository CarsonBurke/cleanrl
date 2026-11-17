"""Read trained ENN weights and audit the chain from activations to policy KL.

Submit through mlq. Final-checkpoint sensitivity is not a reconstruction of
historical Adam updates, and the available saved SiTU control is an older run.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
from types import MethodType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gymnasium as gym
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call, jacrev, vmap
from torch.distributions import Beta, kl_divergence

from cleanrl import ppo_continuous_action_sepclip_enn_dct_v1 as enn
from cleanrl.awr import ppo_continuous_action_ppo_sepclip_control_v1 as control
from cleanrl.shared.runtime import configure_runtime


def summary(value):
    x = value.detach().double().flatten()
    if not torch.isfinite(x).all():
        raise FloatingPointError("nonfinite diagnostic")
    q = torch.quantile(x, torch.tensor([0., .05, .5, .95, 1.], device=x.device, dtype=x.dtype))
    return dict(mean=float(x.mean()), rms=float(x.square().mean().sqrt()),
                min=float(q[0]), p05=float(q[1]), median=float(q[2]), p95=float(q[3]), max=float(q[4]))


def make_agent(module, state):
    envs = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float32),
        single_action_space=gym.spaces.Box(-1, 1, (6,), np.float32))
    agent = module.Agent(envs).cuda().eval()
    agent.load_state_dict(state)
    return agent


def beta_metric(logits):
    logits = logits.double()
    alpha, beta = (F.softplus(logits) + 1).chunk(2, -1)
    sa, sb = logits.sigmoid().chunk(2, -1)
    shared = torch.polygamma(1, alpha + beta)
    return ((torch.polygamma(1, alpha) - shared) * sa.square(),
            -shared * sa * sb,
            (torch.polygamma(1, beta) - shared) * sb.square())


def fisher_trace(jac, metric):
    a, b = jac[:, :6], jac[:, 6:]
    aa, ab, bb = (x.unsqueeze(-1) for x in metric)
    return (aa * a.square() + 2 * ab * a * b + bb * b.square()).sum((1, 2))


def retraction_axis(name):
    if name.endswith("down.weight"):
        return 0
    if name.endswith(("projection.weight", "gate.weight", "up.weight", "head.0.weight")):
        return 1
    return None


def tangent_jacobian(jac, weight, axis):
    norm = weight.norm(dim=axis, keepdim=True)
    unit = weight / norm
    return (jac - (jac * unit).sum(dim=axis + 2, keepdim=True) * unit) / norm


def group_name(name):
    if name.startswith("head") or name == "readout_gain":
        return name
    parts = name.split(".")
    return parts[0] + "." + ".".join(parts[2:])


def compiled_sensitivity(actor):
    def output(parameters, observation):
        return functional_call(actor, parameters, (observation.unsqueeze(0),)).squeeze(0)

    # One joint transform shares the forward/VJP and one specialization per model.
    joint_jacobian = torch.compile(vmap(jacrev(output, argnums=(0, 1)), in_dims=(None, 0)),
                                  fullgraph=True, options={"triton.cudagraphs": False})
    forward = torch.compile(actor, fullgraph=True, options={"triton.cudagraphs": False})

    def evaluate(obs):
        parameters = {name: p.detach() for name, p in actor.named_parameters()}
        logits = forward(obs).detach()
        metric = tuple(x.detach() for x in beta_metric(logits))
        jac, inputs = joint_jacobian(parameters, obs)
        blocks, total, raw_total, count = {}, torch.zeros(len(obs), device="cuda", dtype=torch.float64), torch.zeros(len(obs), device="cuda", dtype=torch.float64), 0
        for name, value in jac.items():
            raw_trace = fisher_trace(value.flatten(2), metric)
            axis = retraction_axis(name)
            projected = tangent_jacobian(value, parameters[name], axis) if axis is not None else value
            trace = fisher_trace(projected.flatten(2), metric)
            blocks[group_name(name)] = dict(parameters=parameters[name].numel(),
                                           retracted_fisher_trace=summary(trace),
                                           raw_fisher_trace=summary(raw_trace),
                                           retracted_logit_jacobian_squared_norm=summary(projected.flatten(2).square().sum((1, 2))),
                                           mean_trace_per_parameter=float(trace.mean()) / parameters[name].numel())
            total += trace
            raw_total += raw_trace
            count += parameters[name].numel()
        alpha, beta = (F.softplus(logits.double()) + 1).chunk(2, -1)
        sa, sb = logits.double().sigmoid().chunk(2, -1)
        concentration = alpha + beta
        mean_jacobian = ((2 * beta * sa / concentration.square()).unsqueeze(-1) * inputs[:, :6]
                         - (2 * alpha * sb / concentration.square()).unsqueeze(-1) * inputs[:, 6:])
        result = dict(parameter_count=count, parameter_fisher_trace=summary(total),
                      raw_parameter_fisher_trace=summary(raw_total), blocks=blocks,
                      input_fisher_trace=summary(fisher_trace(inputs, metric)),
                      input_logit_jacobian_norm=summary(inputs.norm(dim=(1, 2))),
                      physical_mean_input_jacobian_norm=summary(mean_jacobian.norm(dim=(1, 2))),
                      beta_concentration=summary(concentration),
                      logits=summary(logits), readout_gain=summary(actor.readout_gain),
                      logit_metric_diagonal=summary(torch.cat((metric[0], metric[2]), -1)))
        del jac
        return result
    return evaluate


@torch.no_grad()
def weight_and_activation_report(agent, observations, is_enn):
    result = {"actor_readout_gain": summary(agent.actor.readout_gain),
              "actor_head_bias": summary(agent.actor.head[0].bias)}
    for trunk_name, trunk in (("actor", agent.actor), ("critic", agent.critic)):
        raw_first = trunk.first(observations)
        first = F.normalize(raw_first, dim=-1)
        raw_second = trunk.second(8 * first)
        second = F.normalize(raw_second, dim=-1)
        result[trunk_name] = dict(first_raw_norm=summary(raw_first.norm(dim=-1)),
                                  second_raw_norm=summary(raw_second.norm(dim=-1)),
                                  residual_sum_norm=summary((first + second).norm(dim=-1)),
                                  residual_cosine=summary((first * second).sum(-1)),
                                  first_normalization_gain=summary(1 / raw_first.norm(dim=-1)),
                                  second_normalization_gain=summary(1 / raw_second.norm(dim=-1)),
                                  residual_normalization_gain=summary(1 / (first + second).norm(dim=-1)))
        for stage_name, stage, inputs in (("first", trunk.first, observations),
                                           ("second", trunk.second, 8 * first)):
            branch = stage[0]
            row = dict(down_singular_values=torch.linalg.svdvals(branch.down.weight).cpu().tolist())
            if is_enn:
                z = branch.projection(inputs)
                coeff = branch.activation.coefficients
                omega = branch.activation.frequencies
                phase = (z.unsqueeze(-1) + 1 - 1 / 512) * omega
                slopes = -coeff * omega * phase.sin()
                curvature = -coeff * omega.square() * phase.cos()
                unit_rows = F.normalize(branch.projection.weight, dim=1)
                tangent_input_energy = inputs.square().sum(-1, keepdim=True) - (inputs @ unit_rows.T).square()
                row.update(projection_row_norms=summary(branch.projection.weight.norm(dim=1)),
                           projection_bias=summary(branch.projection.bias), preactivation=summary(z),
                           coefficient_rms_by_odd_mode=coeff.square().mean(0).sqrt().cpu().tolist(),
                           derivative_rms_by_odd_mode=slopes.square().mean((0, 1)).sqrt().cpu().tolist(),
                           curvature_rms_by_odd_mode=curvature.square().mean((0, 1)).sqrt().cpu().tolist(),
                           actual_derivative=summary(slopes.sum(-1)),
                           low_mode_derivative=summary(slopes[..., 0]),
                           high_modes_derivative=summary(slopes[..., 1:].sum(-1)),
                           actual_curvature=summary(curvature.sum(-1)),
                           low_mode_curvature=summary(curvature[..., 0]),
                           negative_slope_fraction=float((slopes.sum(-1) < 0).float().mean()),
                           derivative_energy_cross_term_factor=float(slopes.sum(-1).square().mean() / slopes.square().sum(-1).mean()),
                           highest_mode_phase_rms_at_coordinate_noise_0p0024=summary(
                               0.0024 * omega[-1] * tangent_input_energy.clamp_min(0).sqrt()),
                           outside_principal_interval=float((z.abs() > 1).float().mean()))
            result[trunk_name][stage_name] = row
    return result


def remove_high_input_derivatives(agent, stages):
    """Retain exactly the forward values and ALL direct coefficient derivatives."""
    def forward(self, x):
        basis = self.basis(x)
        mask = torch.zeros_like(self.frequencies)
        mask[0] = 1
        basis_st = basis.detach() + mask * (basis - basis.detach())
        return (basis_st * self.coefficients).sum(-1)
    result = copy.deepcopy(agent)
    for name in stages:
        activation = getattr(result.actor, name)[0].activation
        activation.forward = MethodType(forward, activation)
    return result


@torch.no_grad()
def perturbation_report(agent, obs, seed):
    """Actual KL under synthetic changes; does not imitate historical Adam alignment."""
    actor = agent.actor
    forward = torch.compile(actor, fullgraph=True, options={"triton.cudagraphs": False})
    parameters = dict(actor.named_parameters())
    original = {name: p.clone() for name, p in parameters.items()}
    alpha, beta = (F.softplus(forward(obs).double()) + 1).chunk(2, -1)
    old = Beta(alpha.clone(), beta.clone())
    generator = torch.Generator(device="cuda").manual_seed(seed)
    rows = []
    for normalization in ("equal_per_coordinate_rms", "equal_total_l2"):
        for block in ("all", "first", "second", "head", "readout_gain"):
            names = [name for name in parameters if block == "all" or name.startswith(block)]
            n = sum(parameters[name].numel() for name in names)
            for amplitude in (0.0, 0.00024, 0.0024):
                values = []
                for _ in range(8):
                    for name, p in parameters.items():
                        p.copy_(original[name])
                    scale = amplitude if normalization == "equal_per_coordinate_rms" else amplitude / np.sqrt(n)
                    for name in names:
                        signs = torch.randint(0, 2, original[name].shape, generator=generator, device="cuda") * 2 - 1
                        parameters[name].add_(signs, alpha=scale)
                    for name, p in parameters.items():
                        axis = retraction_axis(name)
                        if axis is not None:
                            p.div_(p.norm(dim=axis, keepdim=True))
                    a, b = (F.softplus(forward(obs).double()) + 1).chunk(2, -1)
                    values.append(kl_divergence(old, Beta(a, b)).sum(-1))
                rows.append(dict(normalization=normalization, block=block, amplitude=amplitude,
                                 affected_parameters=n, exact_old_to_perturbed_kl=summary(torch.stack(values))))
    for name, p in parameters.items():
        p.copy_(original[name])
    return rows


def collect_enn_states(agent, checkpoint, steps, seed):
    """New final-policy rollouts with frozen saved per-environment observation stats."""
    envs = enn.make_mujoco_vector_env("HalfCheetah-v4", 16, num_threads=2)
    means, variances = (checkpoint["obs_norm"][key] for key in ("means", "variances"))
    mirror = enn.ResidualHostMirror(agent.actor, 16)
    sampler = enn.make_beta_sampler(16, 6, -np.ones(6, np.float32), np.ones(6, np.float32))
    rng = np.random.default_rng(seed)
    rows, episode_returns, disagreement = [], [], []
    try:
        raw, _ = envs.reset(seed=seed)
        for step in range(steps):
            obs = np.clip((raw - means) / np.sqrt(variances + 1e-8), -10, 10).astype(np.float32)
            logits = mirror(obs)
            if step % 128 == 0:
                with torch.no_grad():
                    expected = agent.actor(torch.as_tensor(obs, device="cuda")).cpu().numpy()
                disagreement.append(float(np.max(np.abs(logits - expected))))
            _, physical = sampler(logits, rng)
            if step >= steps // 2:
                rows.append(obs.copy())
            raw, _, _, _, infos = envs.step(physical)
            for info in infos.get("final_info", ()):
                if info and "episode" in info:
                    episode_returns.append(float(info["episode"]["r"]))
    finally:
        envs.close()
    return torch.as_tensor(np.concatenate(rows), device="cuda"), dict(
        protocol="new final-policy states, frozen per-env saved obs normalization, discard first half of states",
        total_transitions=steps * 16, retained_states=len(rows) * 16,
        completed_episode_count=len(episode_returns), episode_return_mean=float(np.mean(episode_returns)),
        maximum_observed_host_cuda_logit_error=max(disagreement))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--enn", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.manual_seed(1)
    checkpoint = torch.load(args.enn, map_location="cuda", weights_only=False)
    reference_checkpoint = torch.load(args.reference, map_location="cuda", weights_only=False)
    agent = make_agent(enn, checkpoint["agent"])
    reference = make_agent(control, reference_checkpoint["model"])
    own_states, collection = collect_enn_states(agent, checkpoint, 2048, 1)
    reference_states = reference_checkpoint["batch"]["obs"].reshape(-1, 17)
    report = dict(enn_checkpoint=str(args.enn), reference_checkpoint=str(args.reference),
                  enn_sha256=hashlib.sha256(args.enn.read_bytes()).hexdigest(),
                  reference_qualification="older 8454-return control; not the fresh matched 8923-return run",
                  collection=collection,
                  limitations=["Only final ENN checkpoint exists: no early weights, Adam moments or historical update vectors.",
                               "Normalized observation vectors shared between models; normalizers and visited distributions differ.",
                               "Derivative masks are chain-rule decompositions with identical forwards, not alternate policies.",
                               "Parameter perturbations are synthetic, retracted, and do not reconstruct training updates."],
                  populations={})
    torch.save({"enn_final_policy_observations": own_states, "historical_control_observations": reference_states},
               args.out.with_suffix(".observations.pt"))
    variants = {"enn": agent, "historical_situ": reference,
                "enn_without_first_high_input_derivatives": remove_high_input_derivatives(agent, ["first"]),
                "enn_without_second_high_input_derivatives": remove_high_input_derivatives(agent, ["second"]),
                "enn_without_both_high_input_derivatives": remove_high_input_derivatives(agent, ["first", "second"])}
    evaluators = {name: compiled_sensitivity(model.actor) for name, model in variants.items()}
    for population, states in (("enn_visited", own_states), ("historical_control_visited", reference_states)):
        obs = states[torch.linspace(0, len(states) - 1, 64, device="cuda").long()].detach()
        larger = states[torch.linspace(0, len(states) - 1, 1024, device="cuda").long()].detach()
        row = dict(enn_weights=weight_and_activation_report(agent, larger, True),
                   control_weights=weight_and_activation_report(reference, larger, False), sensitivity={})
        report["populations"][population] = row
        for name, model in variants.items():
            if name.startswith("enn_without"):
                with torch.no_grad():
                    if not torch.equal(model.actor(obs), agent.actor(obs)):
                        raise AssertionError("derivative intervention changed forward values")
            print(f"sensitivity {population} {name}", flush=True)
            row["sensitivity"][name] = evaluators[name](obs)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
        for name in ("enn", "historical_situ"):
            print(f"perturbations {population} {name}", flush=True)
            row.setdefault("perturbations", {})[name] = perturbation_report(variants[name], larger, 1)
        report["populations"][population] = row
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(output=str(args.out), collection=collection)), flush=True)


if __name__ == "__main__":
    main()
