"""CUDA architecture/range audit of ENN v3; submit through mlq.

Fixed input gains are diagnostic forward changes, not trained policies. Initial
states are reconstructed with the frozen initializer, stochastic host rollout,
normalizers and episode staggering, rather than inferred from trained states.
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
from torch.nn import functional as F
from torch.distributions import Beta, kl_divergence

from cleanrl import ppo_continuous_action_sepclip_enn_author_init_v3 as module
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.vector_norm import VectorObsNorm, VectorRewardNorm


def summary(x):
    x = x.detach().double().flatten()
    if not torch.isfinite(x).all():
        raise FloatingPointError("nonfinite measurement")
    q = torch.quantile(x, torch.tensor([0., .05, .5, .95, 1.], device="cuda", dtype=torch.float64))
    return dict(mean=float(x.mean()), rms=float(x.square().mean().sqrt()),
                min=float(q[0]), p05=float(q[1]), median=float(q[2]), p95=float(q[3]), max=float(q[4]))


def actor_parameters(state):
    return {name.removeprefix("actor."): value.detach().clone()
            for name, value in state.items() if name.startswith("actor.") and not name.endswith("frequencies")}


def retract(parameters):
    result = {}
    for name, value in parameters.items():
        if name.endswith("down.weight"):
            value = F.normalize(value, dim=0)
        elif name == "head.0.weight":
            value = F.normalize(value, dim=1)
        result[name] = value
    return result


def make_forward(omega):
    def forward(parameters, observations, gains):
        def stage(inputs, name, gain):
            prefix = name + ".0."
            z = F.linear(inputs, parameters[prefix + "projection.weight"], parameters[prefix + "projection.bias"])
            scaled = gain * z
            basis = torch.cos((scaled[..., None] + (1 - 1 / 512)) * omega)
            activation = (basis * parameters[prefix + "activation.coefficients"]).sum(-1)
            raw = F.linear(activation, parameters[prefix + "down.weight"])
            return z, activation, raw
        z1, a1, r1 = stage(observations, "first", gains[0])
        h1 = F.normalize(r1, dim=-1)
        z2, a2, r2 = stage(8 * h1, "second", gains[1])
        h2 = F.normalize(r2, dim=-1)
        final = 8 * F.normalize(h1 + h2, dim=-1)
        logits = parameters["readout_gain"] * F.linear(final, parameters["head.0.weight"], parameters["head.0.bias"])
        return logits, z1, a1, r1, z2, a2, r2
    return torch.compile(forward, fullgraph=True, options={"triton.cudagraphs": False})


def distribution(logits):
    a, b = (F.softplus(logits) + 1).double().chunk(2, -1)
    return Beta(a, b)


def rank(activation):
    x = activation.double() - activation.double().mean(0)
    spectrum = torch.linalg.eigvalsh(x.T @ x / len(x)).clamp_min(0)
    probabilities = spectrum / spectrum.sum()
    return dict(effective_rank=float(torch.exp(-(probabilities * probabilities.clamp_min(1e-30).log()).sum())),
                top1_energy_fraction=float(probabilities[-1]))


def masked_rms(x, mask):
    return float(x[mask].square().mean().sqrt()) if mask.any() else None


def balanced_sample(states):
    """One row per vector step, rotating environments rather than always env0."""
    steps = torch.arange(len(states) // 16, device="cuda")
    return states[16 * steps + steps.remainder(16)]


@torch.no_grad()
def activation_curves(parameters, observations, forward, omega):
    out = forward(parameters, observations, torch.ones(2, device="cuda"))
    grid = torch.linspace(-4, 4, 801, device="cuda")
    basis = torch.cos((grid[:, None] + (1 - 1 / 512)) * omega)
    sine = torch.sin((grid[:, None] + (1 - 1 / 512)) * omega)
    initial = (2 / 512) * torch.tensor([-207.6068, -23.1526, -8.3292, -4.2629, -2.5883, -1.5147], device="cuda")
    result = dict(grid=grid.cpu().tolist(), stages={},
                  initial_reference=dict(value=(basis * initial).sum(-1).cpu().tolist(),
                                         first_derivative=(-(sine * initial * omega).sum(-1)).cpu().tolist(),
                                         second_derivative=(-(basis * initial * omega.square()).sum(-1)).cpu().tolist()),
                  x_label="Affine preactivation z = Wx+b; bias already included, no extra bias shift")
    for name, index in (("first", 1), ("second", 4)):
        z = out[index]
        coeff = parameters[name + ".0.activation.coefficients"]
        slopes = -(coeff * omega * torch.sin((z[..., None] + (1 - 1 / 512)) * omega)).sum(-1)
        order = torch.argsort(slopes.square().mean(0))
        rows = []
        for quantile in (.1, .5, .9):
            neuron = int(order[round((len(order) - 1) * quantile)])
            c = coeff[neuron]
            histogram = torch.histc(z[:, neuron], bins=100, min=-4, max=4)
            rows.append(dict(neuron=neuron, selection_derivative_rms_quantile=quantile,
                             derivative_rms=float(slopes[:, neuron].square().mean().sqrt()),
                             projection_bias=float(parameters[name + ".0.projection.bias"][neuron]),
                             coefficients=c.cpu().tolist(), occupancy_counts=histogram.cpu().tolist(),
                             occupancy_edges=torch.linspace(-4, 4, 101, device="cuda").cpu().tolist(),
                             outside_plot_fraction=float((z[:, neuron].abs() > 4).float().mean()),
                             visited_p01_p99=torch.quantile(z[:, neuron], torch.tensor([.01, .99], device="cuda")).cpu().tolist(),
                             value=(basis * c).sum(-1).cpu().tolist(),
                             first_derivative=(-(sine * c * omega).sum(-1)).cpu().tolist(),
                             second_derivative=(-(basis * c * omega.square()).sum(-1)).cpu().tolist()))
        result["stages"][name] = rows
    return result


@torch.no_grad()
def stage_report(parameters, name, gain, z, activation, raw, omega):
    scaled = gain * z
    coefficient = parameters[name + ".0.activation.coefficients"]
    phase = (scaled[..., None] + (1 - 1 / 512)) * omega
    slope = -(coefficient * omega * gain * phase.sin()).sum(-1)
    curvature = -(coefficient * (omega * gain).square() * phase.cos()).sum(-1)
    intrinsic_slope = -(coefficient * omega * phase.sin()).sum(-1)
    intrinsic_curvature = -(coefficient * omega.square() * phase.cos()).sum(-1)
    inside = (scaled >= -1 + 1 / 512) & (scaled <= 1 + 1 / 512)
    near = (torch.remainder(scaled - (1 + 1 / 512) + 1, 2) - 1).abs() < .05
    # Reflection symmetry is structural and independent of learned coefficients.
    reflected = 2 + 2 / 512 - scaled
    reflected_value = (coefficient * torch.cos((reflected[..., None] + (1 - 1 / 512)) * omega)).sum(-1)
    return dict(preactivation=summary(z), scaled_preactivation=summary(scaled),
                outside_principal_fraction=float((~inside).float().mean()),
                near_reflection_fold_fraction=float(near.float().mean()),
                negative_slope_fraction=float((slope < 0).float().mean()),
                negative_slope_inside=float((slope[inside] < 0).float().mean()) if inside.any() else None,
                negative_slope_outside=float((slope[~inside] < 0).float().mean()) if (~inside).any() else None,
                slope_rms_inside=masked_rms(slope, inside), slope_rms_outside=masked_rms(slope, ~inside),
                curvature_rms_inside=masked_rms(curvature, inside), curvature_rms_outside=masked_rms(curvature, ~inside),
                slope=summary(slope), curvature=summary(curvature), raw_output_norm=summary(raw.norm(dim=-1)),
                intrinsic_dct_slope_wrt_scaled_z=summary(intrinsic_slope),
                intrinsic_dct_curvature_wrt_scaled_z=summary(intrinsic_curvature),
                identity_relative_rmse=float((activation - scaled).norm() / scaled.norm()),
                activation_rank=rank(activation),
                reflection_identity_max_error=float((activation - reflected_value).abs().max()))


def initial_agent_and_states():
    torch.manual_seed(1)
    np.random.seed(1)
    envs = module.make_mujoco_vector_env("HalfCheetah-v4", 16, num_threads=2)
    try:
        agent = module.Agent(envs).cuda().eval()
        initializer = torch.compile(agent.initialize_matrices, fullgraph=True,
                                    options={"triton.cudagraphs": False})
        initializer()
        obs_norm = VectorObsNorm(16, (17,))
        rew_norm = VectorRewardNorm(16, .99)
        mirror = module.ResidualHostMirror(agent.actor, 16)
        sampler = module.make_beta_sampler(16, 6, -np.ones(6, np.float32), np.ones(6, np.float32))
        rng = np.random.default_rng(1)
        def act(obs):
            return sampler(mirror(obs), rng)[1]
        phases = module.compute_phase_offsets(16, 1000, 1)
        warm = module.run_phase_warmup(envs, obs_norm=obs_norm, rew_norm=rew_norm, act_fn=act,
                                       horizon=1000, phase_offsets=phases, seed=1)
        observations = warm.next_obs
        rows = []
        for _ in range(1024):
            rows.append(observations.copy())
            raw, reward, terms, truncations, infos = envs.step(act(observations))
            rew_norm.normalize(reward, terms)
            observations, _ = obs_norm.normalize_step(raw, terms, truncations, infos)
        return agent, torch.as_tensor(np.concatenate(rows), device="cuda")
    finally:
        envs.close()


@torch.no_grad()
def audit_model(parameters, observations, forward, omega, actual_post=None):
    gains_list = ((1., 1.), (.5, .5), (.25, .25), (1., .5), (.5, 1.))
    rows = []
    base = forward(parameters, observations, torch.ones(2, device="cuda"))[0]
    baseline = distribution(base)
    generator = torch.Generator(device="cuda").manual_seed(1)
    # Paired perturbations at fixed parameter scale for every gain condition.
    directions = [{name: (2 * torch.randint(0, 2, value.shape, generator=generator, device="cuda") - 1).to(value.dtype)
                   for name, value in parameters.items()} for _ in range(8)]
    for gains in gains_list:
        gain_tensor = torch.tensor(gains, device="cuda")
        out = forward(parameters, observations, gain_tensor)
        policy = distribution(out[0])
        row = dict(gains=gains, base_policy_kl_from_gain1=summary(kl_divergence(baseline, policy).sum(-1)),
                   physical_mean=summary(2 * policy.mean - 1),
                   physical_mean_shift_from_gain1=summary(2 * (policy.mean - baseline.mean)),
                   concentration=summary(policy.concentration1 + policy.concentration0),
                   first=stage_report(parameters, "first", gains[0], out[1], out[2], out[3], omega),
                   second=stage_report(parameters, "second", gains[1], out[4], out[5], out[6], omega))
        jitter = []
        for direction in directions:
            changed = retract({name: value + .00024 * direction[name] for name, value in parameters.items()})
            changed_policy = distribution(forward(changed, observations, gain_tensor)[0])
            jitter.append(kl_divergence(policy, changed_policy).sum(-1))
        row["synthetic_coordinate_rms_0p00024_kl"] = summary(torch.stack(jitter))
        radial = []
        for factor in (.9, .99, 1.01, 1.1):
            changed = distribution(forward(parameters, factor * observations, gain_tensor)[0])
            radial.append(dict(factor=factor,
                               policy_kl=summary(kl_divergence(policy, changed).sum(-1)),
                               physical_mean_change=summary(2 * (changed.mean - policy.mean))))
        row["synthetic_radial_response"] = radial
        if actual_post is not None:
            post_policy = distribution(forward(actual_post, observations, gain_tensor)[0])
            row["recorded_displacement_under_changed_gain_kl"] = summary(kl_divergence(policy, post_policy).sum(-1))
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    configure_runtime(matmul_precision="highest", allow_tf32=False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    initial, initial_states = initial_agent_and_states()
    initial_parameters = {name: p.detach().clone() for name, p in initial.actor.named_parameters()}
    omega = initial.actor.first[0].activation.frequencies.detach()
    forward = make_forward(omega)
    reference_forward = torch.compile(initial.actor, fullgraph=True, options={"triton.cudagraphs": False})
    initial_obs = balanced_sample(initial_states)
    with torch.no_grad():
        expected = reference_forward(initial_obs)
        torch.testing.assert_close(forward(initial_parameters, initial_obs, torch.ones(2, device="cuda"))[0], expected,
                                   atol=2e-5, rtol=2e-5)
    report = dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  initial_population="Reconstructed seed1 initial-policy rollout, matching warmup/normalization/staggering; not a saved historical rollout.",
                  qualifications=["Fixed gains change forward policies and do not establish performance benefits.",
                                  "Lower gain changes both visited phase/domain and the effective scale of parameter perturbations; its KL effect is not an isolated folding intervention.",
                                  "Reported slope/curvature include gain factors and are with respect to original unscaled z; separate intrinsic DCT fields differentiate scaled z.",
                                  "Perturbations share directions/absolute scale; they are not actual Adam updates.",
                                  "Recorded displacement under changed gains transports the same weights into a different architecture, not an optimizer replay.",
                                  "Radial rescaling is a synthetic normalized-vector intervention, not a physics rollout and may exceed observation clip bounds.",
                                  "Reflection symmetry of individual features does not prove whole-network state aliasing."],
                  initial_policy=audit_model(initial_parameters, initial_obs, forward, omega), checkpoints=[])
    curves = dict(initial=activation_curves(initial_parameters, initial_obs, forward, omega), checkpoints=[])
    curve_path = args.out.with_suffix(".curves.json")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    curve_path.write_text(json.dumps(curves) + "\n")
    for path in args.snapshot:
        snapshot = torch.load(path, map_location="cuda", weights_only=False)
        pre = actor_parameters(snapshot["pre_update"]["model"])
        post = actor_parameters(snapshot["model"])
        states = balanced_sample(snapshot["batch"]["obs"])
        initial.load_state_dict(snapshot["pre_update"]["model"])
        with torch.no_grad():
            expected = reference_forward(states)
            pure = forward(pre, states, torch.ones(2, device="cuda"))[0]
            parity_error = float((pure - expected).abs().max())
            # Independent trained-policy host/CUDA audit observed up to 8.6e-5;
            # record the compiled-forward discrepancy and reject larger errors.
            torch.testing.assert_close(pure, expected, atol=1e-4, rtol=3e-5)
        report["checkpoints"].append(dict(step=snapshot["global_step"], path=str(path),
                                           maximum_compiled_forward_parity_error=parity_error,
                                           trained=audit_model(pre, states, forward, omega, post),
                                           initialized_on_trained_inputs=audit_model(initial_parameters, states, forward, omega)))
        curves["checkpoints"].append(dict(step=snapshot["global_step"],
                                           **activation_curves(pre, states, forward, omega)))
        args.out.write_text(json.dumps(report, indent=2) + "\n")
        curve_path.write_text(json.dumps(curves) + "\n")
        print(json.dumps(dict(step=snapshot["global_step"], output=str(args.out))), flush=True)
    print(json.dumps(dict(output=str(args.out), checkpoints=len(report["checkpoints"]))), flush=True)


if __name__ == "__main__":
    main()
