"""High-precision, model-preselected counterfactual audit; execute through mlq.

This is evaluation, not training. One state per source episode is chosen by
capture age, never by return/error. Two policy-whitened action directions are
selected from model derivatives/actor change before any new physics is run.
"""
from __future__ import annotations

import argparse
from dataclasses import fields
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import audit_q_contrast_legacy_mechanism as engine
from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime

ENGINE_SHA256 = "4353e028e08408d8617579cede2c0c30b3f3bacd6e1cd9efc2be01a83af6a2d1"


# Manual SALE derivative algebra reviewed in the frozen 227e audit.
TANGENT_ORIGIN_SHA256 = "227e5e0fe4537dd84b17577808911061b621f76a2c373d07a9dc9c8b2586cd90"

def head_parameters(agent):
    return torch.cat((agent.critic.head_weight, agent.critic.head_bias[:, None]), -1)

def _linear_tangents(layer, value, first, second):
    return layer(value), F.linear(first, layer.weight), F.linear(second, layer.weight)

def _elu_tangents(value, first, second):
    slope = torch.where(value > 0, torch.ones_like(value), value.clamp_max(0).exp())
    curvature = torch.where(value > 0, torch.zeros_like(value), slope)
    return F.elu(value), slope*first, curvature*first.square()+slope*second

def _avg_l1_tangents(value, first, second):
    raw_scale = value.abs().mean(-1, keepdim=True)
    scale = raw_scale.clamp_min(1e-8)
    active = (raw_scale >= 1e-8).to(value.dtype)
    first_scale = active*(value.sign()*first).mean(-1, keepdim=True)
    second_scale = active*(value.sign()*second).mean(-1, keepdim=True)
    normalized = value/scale
    first_normalized = (first-normalized*first_scale)/scale
    second_normalized = (second-normalized*second_scale-2*first_normalized*first_scale)/scale
    return normalized, first_normalized, second_normalized

def manual_feature_tangents(agent, states, actions, direction, route="full"):
    """Exact piecewise first/second action tangents; ordinary compile-safe tensor ops.

    Abs/clamp/ELU boundary conventions match their PyTorch point derivatives.
    This replaces a compiler-broken nested forward/reverse AD transform, not
    the model. CUDA autograd and finite differences validate it in contracts.
    """
    encoder, critic = agent.fixed_encoder, agent.critic
    zs = encoder.zs(states)
    zero_zs = torch.zeros_like(zs)
    encoded = _linear_tangents(encoder.zsa1, torch.cat((zs, actions), -1),
                               torch.cat((zero_zs, direction), -1),
                               torch.cat((zero_zs, torch.zeros_like(direction)), -1))
    encoded = _elu_tangents(*encoded)
    encoded = _elu_tangents(*_linear_tangents(encoder.zsa2, *encoded))
    zsa, first_zsa, second_zsa = _linear_tangents(encoder.zsa3, *encoded)
    if route == "direct":
        first_zsa, second_zsa = torch.zeros_like(first_zsa), torch.zeros_like(second_zsa)
    raw_direction = torch.zeros_like(direction) if route == "sale" else direction
    sa = torch.cat((states, actions), -1)
    first_sa = torch.cat((torch.zeros_like(states), raw_direction), -1)
    second_sa = torch.zeros_like(sa)
    values, firsts, seconds = [], [], []
    for input_layer, middle, final in ((critic.q01, critic.q1, critic.q2),
                                       (critic.q02, critic.q4, critic.q5)):
        value, first, second = _avg_l1_tangents(*_linear_tangents(input_layer, sa, first_sa, second_sa))
        value = torch.cat((value, zsa, zs), -1)
        first = torch.cat((first, first_zsa, zero_zs), -1)
        second = torch.cat((second, second_zsa, zero_zs), -1)
        hidden = _elu_tangents(*_linear_tangents(middle, value, first, second))
        value, first, second = _elu_tangents(*_linear_tangents(final, *hidden))
        values.append(torch.cat((value, torch.ones_like(value[:, :1])), -1))
        firsts.append(torch.cat((first, torch.zeros_like(first[:, :1])), -1))
        seconds.append(torch.cat((second, torch.zeros_like(second[:, :1])), -1))
    return torch.cat(values, -1), torch.cat(firsts, -1), torch.cat(seconds, -1)

def manual_q_geometry(agent, states, actions):
    tangent_fn = graph_compile(lambda s, a, d: manual_feature_tangents(agent, s, a, d))
    basis = torch.eye(actions.shape[-1], device=actions.device, dtype=actions.dtype)
    coefficients = head_parameters(agent).flatten().detach()/2
    firsts, diagonal = [], []
    for direction in basis:
        _, first, second = tangent_fn(states, actions, direction[None].expand_as(actions))
        firsts.append(first.detach())
        diagonal.append((second.detach()*coefficients).sum(-1))
    jacobian = torch.stack(firsts, -1)
    diagonal = torch.stack(diagonal, -1)
    hessian = torch.diag_embed(diagonal)
    for i in range(actions.shape[-1]):
        for j in range(i+1, actions.shape[-1]):
            direction = (basis[i]+basis[j])[None].expand_as(actions)
            second = tangent_fn(states, actions, direction)[2].detach()
            mixed = .5*((second*coefficients).sum(-1)-diagonal[:, i]-diagonal[:, j])
            hessian[:, i, j] = hessian[:, j, i] = mixed
    return jacobian, hessian, tangent_fn

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metadata_path(path):
    return path.with_name(path.stem.removesuffix("_arrays") + ".json")


def load_source_bank(path, requested, capture_age, maximum_horizon):
    bank = np.load(path, allow_pickle=False)
    metadata = json.loads(metadata_path(path).read_text())
    required = ("source_integration_states", "source_raw_observations", "source_episode_ids",
                "source_capture_ages", "normalization_rows")
    missing = [name for name in required if name not in bank]
    if missing:
        raise ValueError(f"Source bank missing exact-state fields: {missing}")
    episodes, ages = bank["source_episode_ids"], bank["source_capture_ages"]
    selected = []
    for episode in np.unique(episodes):
        eligible = np.flatnonzero((episodes == episode) & (ages + maximum_horizon < 1000))
        if eligible.size:
            # Mechanical selection is fixed before the checkpoint is evaluated.
            order = np.lexsort((eligible, np.abs(ages[eligible] - capture_age)))
            selected.append(int(eligible[order[0]]))
        if len(selected) == requested:
            break
    if len(selected) != requested:
        raise ValueError(f"Need {requested} independent source episodes; only {len(selected)} eligible")
    selected = np.asarray(selected)
    records = metadata.get("states")
    if records is None or len(records) != len(episodes):
        raise ValueError("Source metadata lacks one RNG/state-owner record per bank state")
    states = []
    for index in selected:
        record = records[index]
        rng = record.get("environment_rng_state", record.get("rng"))
        if rng is None:
            raise ValueError(f"Source state {index} has no exact environment RNG state")
        states.append({"state": bank["source_integration_states"][index].copy(),
                       "obs": bank["source_raw_observations"][index].copy(),
                       "rng": rng, "age": int(ages[index]),
                       "row": int(bank["normalization_rows"][index]),
                       "episode_id": int(episodes[index])})
    return states, selected, metadata


def configure_policy(checkpoint, observations, policy_source):
    # This function is called before collection and again on the captured
    # states. Always recover the saved post-update actor, not a mutable copy
    # that might already contain the behavior policy from the first call.
    post_actor = {key.removeprefix("actor."): value for key, value in checkpoint.snapshot["agent"].items()
                  if key.startswith("actor.")}
    checkpoint.agent.actor.load_state_dict(post_actor)
    post_alpha, post_beta = checkpoint.policy(observations)
    post_mean = 2 * post_alpha / (post_alpha + post_beta) - 1
    prefit = checkpoint.snapshot.get("prefit") or {}
    available = bool(checkpoint.snapshot.get("prefit_matches_audit", False) and prefit.get("actor"))
    behavior_mean = None
    if available:
        checkpoint.agent.actor.load_state_dict(prefit["actor"])
        alpha, beta = checkpoint.policy(observations)
        behavior_mean = 2 * alpha / (alpha + beta) - 1
    if policy_source == "auto":
        if available:
            policy_source = "behavior"
        elif checkpoint.posterior is not None:
            policy_source = "current"
        else:
            raise ValueError("SALE checkpoint has no matching prefit actor; select --policy-source current explicitly to acknowledge target-policy mismatch")
    if policy_source == "behavior" and not available:
        raise ValueError("Behavior continuation requires a saved matching prefit actor")
    if policy_source == "current":
        checkpoint.agent.actor.load_state_dict(post_actor)
    alpha, beta = checkpoint.policy(observations)
    mean_change = post_mean - behavior_mean if behavior_mean is not None else None
    return policy_source, mean_change, alpha, beta, {
        "saved_behavior_actor_available": available,
        "mean_change_scope": "post-versus-prefit actor at the same frozen-normalized physical states" if available else None,
        "critic_target_policy_alignment": "post-critic SALE checkpoint evaluated under its saved rollout behavior actor" if available and policy_source == "behavior" else
            "not certified: stored legacy posterior has an unknown actor lag" if checkpoint.posterior is not None else
            "not certified: current post-PPO actor differs from the policy that generated critic targets",
    }


def derivative_model(checkpoint, module_name, observations, centers):
    """A fresh CUDA FP64 copy avoids compiled-method aliasing and FD cancellation."""
    if checkpoint.posterior is not None:
        model = checkpoint.module.PolynomialQ(observations.shape[-1], checkpoint.agent.action_dim,
                                             checkpoint.args.critic_features).cuda().double()
        model.load_state_dict(checkpoint.posterior.model.state_dict())
        model.requires_grad_(False)
        states = torch.as_tensor(observations, device="cuda", dtype=torch.float64)
        actions = torch.as_tensor(centers, device="cuda", dtype=torch.float64)
        left, right = checkpoint.agent.pair_left, checkpoint.agent.pair_right
        coefficients = graph_compile(model)(states).detach()
        d = checkpoint.agent.action_dim
        gradient = coefficients[:, 1:1+d] + 3*coefficients[:, 1+d:1+2*d]*actions
        pairs = coefficients[:, 1+2*d:]
        gradient.scatter_add_(1, left[None].expand(len(states), -1), pairs*actions[:, right])
        gradient.scatter_add_(1, right[None].expand(len(states), -1), pairs*actions[:, left])
        hessian = torch.diag_embed(3*coefficients[:, 1+d:1+2*d])
        hessian[:, left, right] = pairs
        hessian[:, right, left] = pairs
        return engine.array(gradient), engine.array(hessian)
    else:
        # Reconstruct rather than deepcopy an object containing compiled bound
        # methods, which could still capture the original FP32 module.
        module = importlib.import_module(module_name)
        saved = checkpoint.snapshot["args"]
        allowed = {field.name for field in fields(module.Args)}
        args = module.Args(**{key: value for key, value in saved.items() if key in allowed})
        import gymnasium as gym
        from types import SimpleNamespace
        spaces = SimpleNamespace(single_action_space=gym.spaces.Box(-1., 1., (checkpoint.agent.action_dim,), np.float32),
                                 single_observation_space=gym.spaces.Box(-np.inf, np.inf, (observations.shape[-1],), np.float64))
        model = module.Agent(spaces, args).cuda().double()
        model.load_state_dict(checkpoint.snapshot["agent"])
        model.requires_grad_(False)

    states = torch.as_tensor(observations, device="cuda", dtype=torch.float64)
    acts = torch.as_tensor(centers, device="cuda", dtype=torch.float64)
    jacobian, hessian, _ = manual_q_geometry(model, states, acts)
    gradient = torch.einsum("bpd,p->bd", jacobian, head_parameters(model).flatten().detach()/2)
    return engine.array(gradient), engine.array(hessian)


def unit_or_fallback(vector, fallback, epsilon=1e-10):
    norm = np.linalg.norm(vector, axis=-1)
    valid = norm > epsilon
    result = np.divide(vector, norm[:, None], out=np.zeros_like(vector), where=valid[:, None])
    result[~valid] = fallback[~valid]
    return result, valid, norm


def select_directions(checkpoint, observations, alpha, beta, mean_change, cli, bank_indices, checkpoint_hash):
    physical_mean = 2 * np.clip(alpha / (alpha + beta), 10 * engine.EPS, 1 - 10 * engine.EPS) - 1
    physical_std = 2 * np.sqrt(alpha * beta / ((alpha + beta) ** 2 * (alpha + beta + 1)))
    if not np.all(np.isfinite(physical_std) & (physical_std > 0)):
        raise ValueError("Invalid behavior action variance at a selected source state")
    if cli.directions:
        source = np.load(cli.directions, allow_pickle=False)
        required = ("source_bank_indices", "checkpoint_sha256", "mean_change_physical",
                    "minimum_curvature_whitened_direction", "minimum_curvature_eigenvalue")
        if any(name not in source for name in required):
            raise ValueError(f"Direction file requires {required}")
        if str(source["checkpoint_sha256"].item()) != checkpoint_hash:
            raise ValueError("Direction file came from a different checkpoint")
        lookup = {int(index): row for row, index in enumerate(source["source_bank_indices"])}
        rows = np.array([lookup[int(index)] for index in bank_indices])
        if "source_observations" in source:
            np.testing.assert_allclose(source["source_observations"][rows], observations, atol=0, rtol=0)
        mean_change = source["mean_change_physical"][rows]
        minimum = source["minimum_curvature_whitened_direction"][rows]
        minimum = minimum / np.linalg.norm(minimum, axis=-1, keepdims=True)
        eigenvalue = source["minimum_curvature_eigenvalue"][rows]
        gradients, hessians = np.full_like(physical_mean, np.nan), np.full((len(observations), alpha.shape[-1], alpha.shape[-1]), np.nan)
        direction_source = "verified external model-direction file"
    else:
        gradients, hessians = derivative_model(checkpoint, cli.module, observations, physical_mean)
        whitened_hessian = physical_std[:, :, None] * hessians * physical_std[:, None, :]
        symmetric = .5 * (whitened_hessian + whitened_hessian.transpose(0, 2, 1))
        eigenvalues, vectors = np.linalg.eigh(symmetric)
        eigenvalue, minimum = eigenvalues[:, 0], vectors[:, :, 0]
        direction_source = "checkpoint-derived, CUDA FP64 action Hessian"
    # Eigenvector sign is arbitrary; make artifact ordering deterministic.
    largest = np.argmax(np.abs(minimum), axis=-1)
    minimum *= np.where(minimum[np.arange(len(minimum)), largest] < 0, -1., 1.)[:, None]
    coordinate_fallback = np.zeros_like(physical_mean)
    coordinate_fallback[:, 0] = 1
    gradient_direction, gradient_valid, gradient_norm = unit_or_fallback(physical_std * gradients, coordinate_fallback)
    if mean_change is not None:
        mean_direction, change_valid, change_norm = unit_or_fallback(mean_change / physical_std, gradient_direction)
        first_label = np.where(change_valid, "actual_actor_mean_change", "q_gradient_fallback").astype(object)
        first_label[~change_valid & ~gradient_valid] = "coordinate_missing_gradient_fallback" if cli.directions else "coordinate_zero_gradient_fallback"
    else:
        mean_direction, change_valid, change_norm = gradient_direction, np.zeros(len(observations), dtype=bool), np.zeros(len(observations))
        first_label = np.where(gradient_valid, "q_gradient_no_saved_actor_change", "coordinate_zero_gradient_fallback")
        mean_change = np.full_like(physical_mean, np.nan)
    whitened = np.stack((mean_direction, minimum), 1)
    return whitened, physical_std[:, None, :] * whitened, {
        "direction_source": direction_source,
        "first_direction_labels": first_label.tolist(),
        "mean_change_available": bool(np.any(change_valid)),
        "zero_mean_change_fallback_count": int((~change_valid).sum()),
        "zero_q_gradient_fallback_count": int((~gradient_valid).sum()) if not cli.directions else None,
        "negative_minimum_curvature_states": int(np.sum(eigenvalue < 0)),
        "direction_pair_absolute_cosine": np.abs(np.sum(whitened[:, 0] * whitened[:, 1], -1)).tolist(),
        "selection_uses_physics_returns": False,
        "selection_precision": "CUDA FP64 parameter-equivalent diagnostic" if not cli.directions else "external file declared",
        "curvature_semantics": "Lowest eigenvector of diag(behavior physical std) H_Q diag(std). It is a local Q direction, not the exact Beta concentration gradient.",
    }, {"selection_action_gradient": gradients, "selection_action_hessian": hessians,
        "mean_change_physical": mean_change, "mean_change_whitened_magnitude": change_norm,
        "q_gradient_whitened_magnitude": gradient_norm, "minimum_curvature_eigenvalue": eigenvalue,
        "minimum_curvature_whitened_direction": minimum}


def make_candidates(alpha, beta, physical_tangents, radii, min_step, max_direction_deviation):
    center = np.clip(alpha / (alpha + beta), 10 * engine.EPS, 1 - 10 * engine.EPS)
    candidates, probes = [center], []
    for direction_id in range(physical_tangents.shape[1]):
        tangent = physical_tangents[:, direction_id] / 2
        plus_bound = np.min(np.where(tangent > 0, (1-engine.EPS-center)/np.maximum(tangent, 1e-30),
                                     np.where(tangent < 0, (center-engine.EPS)/np.maximum(-tangent, 1e-30), np.inf)), axis=-1)
        minus_bound = np.min(np.where(tangent > 0, (center-engine.EPS)/np.maximum(tangent, 1e-30),
                                      np.where(tangent < 0, (1-engine.EPS-center)/np.maximum(-tangent, 1e-30), np.inf)), axis=-1)
        for radius in radii:
            plus, minus = np.minimum(radius, .999*plus_bound), np.minimum(radius, .999*minus_bound)
            left = len(candidates)
            candidates.append(center-minus[:, None]*tangent)
            right = len(candidates)
            candidates.append(center+plus[:, None]*tangent)
            probes.append({"direction_id": direction_id, "requested_radius": radius,
                           "minus": minus, "plus": plus, "minus_index": left, "plus_index": right,
                           "valid": np.minimum(plus, minus) >= min_step})
    candidates = np.stack(candidates, 1).astype(np.float32)
    # Audit the actions actually executed after FP32 native-to-physical mapping.
    # Very narrow policies can quantize nominal nonzero perturbations to zero.
    runtime = (2 * candidates - 1).astype(np.float64)
    for probe in probes:
        tangent = physical_tangents[:, probe["direction_id"]]
        norm_squared = np.square(tangent).sum(-1)
        for side, index, sign in (("plus", probe["plus_index"], 1), ("minus", probe["minus_index"], -1)):
            delta = sign * (runtime[:, index] - runtime[:, 0])
            achieved = (delta * tangent).sum(-1) / norm_squared
            deviation = np.linalg.norm(delta - achieved[:, None] * tangent, axis=-1) / np.maximum(np.linalg.norm(delta, axis=-1), 1e-30)
            probe[f"{side}_nominal"] = probe[side]
            probe[side] = achieved
            probe[f"{side}_direction_deviation"] = deviation
        probe["valid"] = ((np.minimum(probe["plus"], probe["minus"]) >= min_step) &
                          (np.maximum(probe["plus_direction_deviation"], probe["minus_direction_deviation"]) <= max_direction_deviation))
    return candidates, probes


def json_safe(value):
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def save_json(path, content):
    path.write_text(json.dumps(json_safe(content), indent=2, allow_nan=False)+"\n")


def save_source_bank(path, states, checkpoint, cli, checkpoint_hash):
    arrays = {
        "source_integration_states": np.stack([state["state"] for state in states]),
        "source_raw_observations": np.stack([state["obs"] for state in states]),
        "source_episode_ids": np.array([state["episode_id"] for state in states]),
        "source_capture_ages": np.array([state["age"] for state in states]),
        "normalization_rows": np.array([state["row"] for state in states]),
    }
    np.savez_compressed(path, **arrays)
    metadata = {
        "checkpoint_sha256": checkpoint_hash, "module_sha256": digest(checkpoint.module.__file__),
        "protocol": {"policy_source": cli.policy_source, "seed": cli.seed},
        "source_occupancy": "Fresh full episodes under this checkpoint's saved behavior actor, with frozen checkpoint normalizers.",
        "selection_rule": "First requested episodes at a fixed episode age, independent of return or critic error.",
        "states": [{"age": state["age"], "episode_id": state["episode_id"], "normalization_row": state["row"],
                    "raw_observation": state["obs"], "environment_rng_state": state["rng"]} for state in states],
    }
    save_json(metadata_path(path), metadata)
    return metadata


def sample_action_bank(alpha, beta, samples, seed):
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed)
        with torch.no_grad():
            distribution = Beta(torch.as_tensor(alpha, device="cuda"), torch.as_tensor(beta, device="cuda"), validate_args=False)
            original = distribution.sample((samples,)).permute(1, 0, 2)
            clipped = original.clamp(engine.EPS, 1-engine.EPS)
            clipping_fraction = float(((original < engine.EPS) | (original > 1-engine.EPS)).float().mean())
            native = engine.array(clipped)
    return native, {"method": "Independent CUDA Beta draws, isolated CUDA RNG fork",
                    "first_action_seed": seed, "native_clipping_epsilon": engine.EPS,
                    "native_clipping_fraction": clipping_fraction,
                    "replicate_semantics": "The same IID first-action bank is reused across independent continuation replicates; every action at one state shares its continuation quantiles."}


def validate_candidate_contract():
    """Unequal boundary steps and zero quantized actions must remain visible."""
    alpha, beta = np.full((2, 2), 2.), np.full((2, 2), 3.)
    physical = np.array([[[.2, 0.], [.1, .15]], [[.2, 0.], [.1, .15]]])
    _, probes = make_candidates(alpha, beta, physical, [.5, 1.], 1e-4, 1e-3)
    if not all(np.all(probe["valid"]) for probe in probes):
        raise AssertionError("Ordinary representable probes were unexpectedly excluded")
    for probe in probes:
        np.testing.assert_allclose(probe["plus"], probe["plus_nominal"], atol=2e-6)
        np.testing.assert_allclose(probe["minus"], probe["minus_nominal"], atol=2e-6)
    # These intended actions collapse to the same physical FP32 number.
    _, tiny = make_candidates(alpha, beta, physical*1e-12, [.5, 1.], 1e-4, 1e-3)
    if any(np.any(probe["valid"]) for probe in tiny):
        raise AssertionError("Quantized zero steps must be excluded, never reported as zero curvature")


def mathematical_contracts(module_name):
    """Compiled manual CUDA tangents, independently checked by reverse AD."""
    engine.validate_contracts()
    validate_candidate_contract()
    target = importlib.import_module(module_name)
    sale = target if hasattr(target, "Encoder") else importlib.import_module("cleanrl.ppo_continuous_action_q_sale_graph_v8")
    args = sale.Args(hidden_dim=16, zs_dim=16)
    spaces = SimpleNamespace(single_action_space=gym.spaces.Box(-1., 1., (2,), np.float32),
                             single_observation_space=gym.spaces.Box(-np.inf, np.inf, (3,), np.float32))
    agent = sale.Agent(spaces, args).cuda().requires_grad_(False)
    states = torch.randn(4, 3, device="cuda")
    actions = torch.rand(4, 2, device="cuda")-.5
    with torch.inference_mode():
        jacobian, hessian, _ = manual_q_geometry(agent, states, actions)
        gradient = torch.einsum("bpd,p->bd", jacobian, head_parameters(agent).flatten()/2)
    references, second_references = [], []
    for index in range(len(states)):
        action = actions[index].clone().requires_grad_(True)
        q = agent.q_values(states[index:index+1], action[None]).mean()
        first = torch.autograd.grad(q, action, create_graph=True)[0]
        second = torch.stack([torch.autograd.grad(value, action, retain_graph=True)[0] for value in first])
        references.append(first.detach())
        second_references.append(second.detach())
    torch.testing.assert_close(gradient, torch.stack(references), atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(hessian, torch.stack(second_references), atol=5e-5, rtol=5e-4)
    double = sale.Agent(spaces, args).cuda().double().requires_grad_(False)
    double.load_state_dict(agent.state_dict())
    with torch.inference_mode():
        jacobian64, hessian64, _ = manual_q_geometry(double, states.double(), actions.double())
        gradient64 = torch.einsum("bpd,p->bd", jacobian64, head_parameters(double).flatten()/2)
    torch.testing.assert_close(gradient.double(), gradient64, atol=5e-5, rtol=5e-4)
    torch.testing.assert_close(hessian.double(), hessian64, atol=5e-5, rtol=5e-4)
    # A repeated configure_policy call must recover the true post actor before
    # measuring post-minus-prefit change, even after behavior collection.
    snapshot = {"agent": {key: value.clone() for key, value in agent.state_dict().items()},
                "prefit_matches_audit": True,
                "prefit": {"actor": {key: value.clone() for key, value in agent.actor.state_dict().items()}}}
    snapshot["prefit"]["actor"]["4.bias"][:2] += .1
    snapshot["prefit"]["actor"]["4.bias"][2:] -= .1
    wrapper = SimpleNamespace(agent=agent, snapshot=snapshot, posterior=None)
    def policy(x):
        with torch.no_grad():
            return tuple(engine.array(value) for value in agent.policy(torch.as_tensor(x, device="cuda")))
    wrapper.policy = policy
    observed = engine.array(states)
    _, first_change, _, _, _ = configure_policy(wrapper, observed, "behavior")
    _, repeated_change, _, _, _ = configure_policy(wrapper, observed, "behavior")
    np.testing.assert_allclose(first_change, repeated_change, atol=0, rtol=0)
    if not np.any(np.abs(first_change) > 1e-8):
        raise AssertionError("Actor-change contract unexpectedly erased the saved update")
    # First-action draws have their own isolated GPU stream and cannot advance
    # either the source-policy or continuation RNGs.
    before_rng = torch.cuda.get_rng_state().clone()
    one, _ = sample_action_bank(np.full((4, 2), 2., np.float32), np.full((4, 2), 3., np.float32), 8, 310002)
    repeated, _ = sample_action_bank(np.full((4, 2), 2., np.float32), np.full((4, 2), 3., np.float32), 8, 310002)
    other, _ = sample_action_bank(np.full((4, 2), 2., np.float32), np.full((4, 2), 3., np.float32), 8, 310003)
    np.testing.assert_array_equal(one, repeated)
    if np.array_equal(one, other) or not torch.equal(before_rng, torch.cuda.get_rng_state()):
        raise AssertionError("First-action RNG is not independent/reproducible/isolated")
    return {"status": "passed", "audit_sha256": digest(__file__), "engine_sha256": ENGINE_SHA256,
            "target_module": module_name, "target_module_sha256": digest(target.__file__),
            "manual_tangent_origin_sha256": TANGENT_ORIGIN_SHA256,
            "manual_tangent_test_module": sale.__name__, "manual_tangent_test_module_sha256": digest(sale.__file__),
            "checks": ["compiled manual SALE gradient/Hessian inside inference mode vs independent CUDA reverse-over-reverse",
                       "CUDA FP32/FP64 derivative agreement", "saved prefit/post actor change survives repeated policy configuration",
                       "unequal-step derivative weights", "source-episode finite-probe filtering", "executed FP32 zero-step exclusion",
                       "isolated reproducible independent CUDA first-action Beta draws"],
            "scope": "Mathematical audit contracts; no training or policy-performance claim."}


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/HalfCheetah-v4__q_contrast_v2_fresh_cv__1__1794623284/checkpoint.pt"))
    parser.add_argument("--module", default="auto")
    parser.add_argument("--bank", type=Path)
    parser.add_argument("--state-source", choices=("auto", "behavior", "bank"), default="auto",
                        help="SALE defaults to newly collected own-behavior states; bank is an explicit fixed-state sensitivity audit")
    parser.add_argument("--directions", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--prefix", default="precise")
    parser.add_argument("--policy-source", choices=("auto", "behavior", "current"), default="auto")
    parser.add_argument("--states", type=int, default=16)
    parser.add_argument("--source-age", type=int, default=250)
    parser.add_argument("--directions-per-state", type=int, choices=(2,), default=2)
    parser.add_argument("--radii", type=float, nargs="+", default=[.5, 1.])
    parser.add_argument("--replicates", type=int, default=128)
    parser.add_argument("--horizons", type=int, nargs="+", default=[32, 128, 512])
    parser.add_argument("--value-samples", type=int, default=32)
    parser.add_argument("--min-step", type=float, default=1e-4)
    parser.add_argument("--max-direction-deviation", type=float, default=1e-3,
                        help="exclude quantized perturbations departing from their selected direction by more than this relative norm")
    parser.add_argument("--episodes", type=int, default=16, help="fresh whole episodes for separately exported held-out TD diagnostics")
    parser.add_argument("--action-bank-samples", type=int, default=0)
    parser.add_argument("--action-bank-replicates", type=int, default=4)
    parser.add_argument("--contracts-only", action="store_true")
    parser.add_argument("--contract-report", type=Path,
                        help="Required for full physics: successful contracts from this exact runner/module")
    parser.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--seed", type=int, default=1)
    cli = parser.parse_args()
    if cli.states < 2 or cli.episodes < 2 or cli.replicates < 2 or cli.min_step <= 0 or cli.max_direction_deviation <= 0:
        parser.error("Need states/episodes/replicates >=2 and positive min-step")
    if min(cli.radii) <= 0 or min(cli.horizons) <= 0 or len(set(cli.horizons)) != len(cli.horizons) or len(set(cli.radii)) != len(cli.radii):
        parser.error("Radii/horizons must be positive and horizons distinct")
    if cli.value_samples < 2 or cli.value_samples & (cli.value_samples-1):
        parser.error("value-samples must be a power of two")
    if not cli.prefix or any(character in cli.prefix for character in ("/", "\\")):
        parser.error("prefix must be a filename label")
    if cli.action_bank_samples < 0 or (cli.action_bank_samples and (cli.action_bank_samples < 2 or cli.action_bank_replicates < 2)):
        parser.error("Action banks need at least two IID actions and two continuation replicates")
    if not cli.contracts_only and (cli.out_dir is None or cli.contract_report is None):
        parser.error("Full physics requires --out-dir and --contract-report")
    if digest(engine.__file__) != ENGINE_SHA256:
        raise RuntimeError("Frozen counterfactual engine changed; review before using this protocol")
    engine.validate_contracts()
    validate_candidate_contract()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; submit this audit through mlq")
    torch.manual_seed(cli.seed)
    torch._dynamo.config.recompile_limit = 64
    if cli.contracts_only:
        if cli.module == "auto":
            cli.module = "cleanrl.ppo_continuous_action_q_sale_graph_v8"
        contract = mathematical_contracts(cli.module)
        contract["wall_seconds"] = time.perf_counter()-start
        if cli.out_dir:
            cli.out_dir.mkdir(parents=True, exist_ok=True)
            save_json(cli.out_dir/f"{cli.prefix}_contracts.json", contract)
        print(json.dumps(contract, indent=2), flush=True)
        return
    if cli.module == "auto":
        schema = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
        cli.module = (engine.MODULE if "posterior" in schema else
                      "cleanrl.ppo_continuous_action_q_sale_graph_v8" if schema.get("version") == 8 else
                      "cleanrl.ppo_continuous_action_q_sale_v7")
        del schema
    contract = json.loads(cli.contract_report.read_text())
    if (contract.get("status") != "passed" or contract.get("audit_sha256") != digest(__file__)
            or contract.get("engine_sha256") != ENGINE_SHA256 or contract.get("target_module") != cli.module
            or contract.get("target_module_sha256") != digest(importlib.import_module(cli.module).__file__)):
        raise ValueError("Contracts do not match this exact audit/model implementation")
    checkpoint = engine.Checkpoint(cli.checkpoint, cli.module, cli.value_samples)
    checkpoint_hash = digest(cli.checkpoint)
    trained_sha = checkpoint.snapshot.get("implementation_sha256")
    if trained_sha is not None and trained_sha != digest(checkpoint.module.__file__):
        raise ValueError("Checkpoint implementation SHA does not match its loaded model")
    if cli.selection_manifest:
        manifest = json.loads(cli.selection_manifest.read_text())
        if checkpoint_hash not in [entry.get("sha256") for entry in manifest.get("checkpoints", [])]:
            raise ValueError("Checkpoint was not selected by the supplied pre-physics manifest")
    if checkpoint.args.env_id != "HalfCheetah-v4":
        raise ValueError("This exact-state finite-episode protocol is specified for HalfCheetah-v4")
    cli.gamma = checkpoint.args.gamma
    cli.out_dir.mkdir(parents=True, exist_ok=True)
    if cli.state_source == "auto":
        cli.state_source = "bank" if cli.bank is not None or checkpoint.posterior is not None else "behavior"
    fresh, evaluation = None, None
    if cli.state_source == "behavior":
        if cli.bank is not None:
            raise ValueError("--bank and --state-source behavior are mutually exclusive")
        if cli.episodes < cli.states or cli.source_age+max(cli.horizons) >= 1000:
            raise ValueError("Own-policy sources require one episode per state and no fork time-limit crossing")
        cli.policy_source, _, _, _, _ = configure_policy(checkpoint, np.zeros((1, checkpoint.means.shape[-1]), np.float32), cli.policy_source)
        if cli.policy_source != "behavior":
            raise ValueError("Own-behavior source collection requires the saved rollout behavior actor")
        collection_cli = argparse.Namespace(episodes=cli.episodes, states=cli.states, capture_ages=[cli.source_age], seed=cli.seed)
        fresh, states, evaluation = engine.collect(checkpoint, collection_cli)
        selected = np.arange(len(states))
        cli.bank = cli.out_dir/f"{cli.prefix}_source_bank_arrays.npz"
        bank_metadata = save_source_bank(cli.bank, states, checkpoint, cli, checkpoint_hash)
    else:
        cli.bank = cli.bank or Path("benchmarks/q_sale_v7/legacy_verified/legacy_mechanism_arrays.npz")
        states, selected, bank_metadata = load_source_bank(cli.bank, cli.states, cli.source_age, max(cli.horizons))
    rows = np.array([state["row"] for state in states])
    if np.any(rows < 0) or np.any(rows >= len(checkpoint.means)):
        raise ValueError("Source normalization owner rows do not exist in target checkpoint")
    raw = np.stack([state["obs"] for state in states])
    observations = checkpoint.normalize(raw, rows)
    cli.policy_source, mean_change, alpha, beta, policy_report = configure_policy(checkpoint, observations, cli.policy_source)
    whitened, physical, direction_report, direction_arrays = select_directions(
        checkpoint, observations, alpha, beta, mean_change, cli, selected, checkpoint_hash)
    candidates, probes = make_candidates(alpha, beta, physical, cli.radii, cli.min_step, cli.max_direction_deviation)
    episode_ids = np.array([state["episode_id"] for state in states])
    probe_arrays = {
        "source_raw_observations": raw, "source_observations": observations,
        "source_episode_ids": episode_ids, "source_capture_ages": np.array([state["age"] for state in states]),
        "source_integration_states": np.stack([state["state"] for state in states]),
        "source_bank_indices": selected, "normalization_rows": rows,
        "source_policy_alpha": alpha, "source_policy_beta": beta, "source_native_centers": candidates[:, 0],
        "source_observation_means": checkpoint.means[rows], "source_observation_scales": checkpoint.scales[rows],
        "source_reward_scales": checkpoint.reward_scales[rows],
        "initial_native_actions": candidates, "directions": whitened, "physical_directions": physical,
        "query_minus_index": np.array([probe["minus_index"] for probe in probes]),
        "query_plus_index": np.array([probe["plus_index"] for probe in probes]),
        "query_direction_id": np.array([probe["direction_id"] for probe in probes]),
        "query_requested_radius": np.array([probe["requested_radius"] for probe in probes]),
        "query_minus_step": np.stack([probe["minus"] for probe in probes], -1),
        "query_plus_step": np.stack([probe["plus"] for probe in probes], -1),
        "query_minus_nominal_step": np.stack([probe["minus_nominal"] for probe in probes], -1),
        "query_plus_nominal_step": np.stack([probe["plus_nominal"] for probe in probes], -1),
        "query_minus_direction_deviation": np.stack([probe["minus_direction_deviation"] for probe in probes], -1),
        "query_plus_direction_deviation": np.stack([probe["plus_direction_deviation"] for probe in probes], -1),
        "query_valid": np.stack([probe["valid"] for probe in probes], -1),
        "horizons": np.array(cli.horizons), "gamma": np.array(cli.gamma),
        "continuation_seeds": np.array([cli.seed+100003*r+1009 for r in range(cli.replicates)]),
        "checkpoint_sha256": np.array(checkpoint_hash),
    }
    action_bank, action_bank_sampling = None, None
    if cli.action_bank_samples:
        action_bank, action_bank_sampling = sample_action_bank(alpha, beta, cli.action_bank_samples, cli.seed+310001)
        probe_arrays.update({"action_bank_native_actions": action_bank, "action_bank_alpha": alpha,
                             "action_bank_beta": beta, "action_bank_first_action_seed": np.array(cli.seed+310001),
                             "action_bank_continuation_seeds": np.array([cli.seed+20000033+100003*r+1009 for r in range(cli.action_bank_replicates)])})
    selection = {
        "protocol": vars(cli), "checkpoint_sha256": checkpoint_hash,
        "audit_sha256": digest(__file__), "engine_sha256": ENGINE_SHA256,
        "manual_tangent_origin_sha256": TANGENT_ORIGIN_SHA256,
        "contract_report_sha256": digest(cli.contract_report),
        "selection_manifest_sha256": digest(cli.selection_manifest) if cli.selection_manifest else None,
        "module_sha256": digest(checkpoint.module.__file__),
        "source_bank_sha256": digest(cli.bank), "source_bank_metadata_sha256": digest(metadata_path(cli.bank)),
        "source_bank_checkpoint_sha256": bank_metadata.get("checkpoint_sha256"),
        "direction_file_sha256": digest(cli.directions) if cli.directions else None,
        "source_bank_indices": selected, "source_episode_ids": episode_ids,
        "source_episode_clusters": len(np.unique(episode_ids)),
        "policy": policy_report, "direction_selection": direction_report,
        "directions_are_state_specific": True,
        "selection_locked_before_new_physics": cli.state_source == "bank",
        "selection_locked_before_counterfactual_physics": True,
        "selection_uses_physics_returns": False,
        "source_occupancy_scope": ("Fresh saved-behavior source episodes with frozen checkpoint normalization." if cli.state_source == "behavior" else
                                   "Explicit reused-state sensitivity bank; not asserted to represent the target behavior occupancy."),
        "action_bank_sampling": action_bank_sampling,
        "queries": probes,
    }
    selection_json = cli.out_dir/f"{cli.prefix}_selection.json"
    save_json(selection_json, selection)
    np.savez_compressed(cli.out_dir/f"{cli.prefix}_selection_arrays.npz", **probe_arrays, **direction_arrays)
    print(f"selection locked: {len(states)} source episodes, {candidates.shape[1]} candidates/state, {cli.replicates} independent continuation replicates", flush=True)
    timings = {"load_and_direction_selection_seconds": time.perf_counter()-start}
    if fresh is None:
        phase = time.perf_counter()
        fresh_cli = argparse.Namespace(episodes=cli.episodes, states=cli.episodes, capture_ages=[250], seed=cli.seed)
        fresh, _, evaluation = engine.collect(checkpoint, fresh_cli)
        timings["fresh_evaluation_seconds"] = time.perf_counter()-phase
    predictions = engine.prediction_queries(checkpoint, states, candidates, probes, observations) if checkpoint.posterior is not None else {}
    phase = time.perf_counter()
    physics, physics_arrays = engine.physics_branches(checkpoint, states, candidates, cli)
    timings["physics_seconds"] = time.perf_counter()-phase
    action_bank_protocol, action_bank_arrays = {}, {}
    if action_bank is not None:
        action_cli = argparse.Namespace(**vars(cli))
        action_cli.seed = cli.seed+20000033
        action_cli.replicates = cli.action_bank_replicates
        phase = time.perf_counter()
        action_bank_protocol, bank_returns = engine.physics_branches(checkpoint, states, action_bank, action_cli)
        timings["action_bank_physics_seconds"] = time.perf_counter()-phase
        action_bank_arrays = {f"action_bank_{name}": value for name, value in bank_returns.items()}
    phase = time.perf_counter()
    calibration, calibration_arrays = engine.calibration_report(predictions, physics_arrays, probes, cli, episode_ids) if predictions else ({}, {})
    timings["calibration_seconds"] = time.perf_counter()-phase
    t, e = fresh["rewards"].shape
    heldout = {
        "heldout_shape": np.array([t, e]),
        "heldout_raw_observations": fresh["raw_observations"].reshape(t*e, -1),
        "heldout_raw_next": fresh["raw_next"].reshape(t*e, -1),
        "heldout_observations": fresh["observations"].reshape(t*e, -1),
        "heldout_native_actions": fresh["native"].reshape(t*e, -1),
        "heldout_raw_rewards": fresh["raw_rewards"].reshape(-1),
        "heldout_terminations": fresh["terminations"].reshape(-1),
        "heldout_truncations": fresh["truncations"].reshape(-1),
        "heldout_normalization_rows": np.tile(np.arange(e) % len(checkpoint.means), t),
        "heldout_episode_ids": np.tile(np.arange(e), t),
        "heldout_time_indices": np.repeat(np.arange(t), e),
    }
    timings["runner_wall_seconds_before_export"] = time.perf_counter()-start
    report = {
        **selection, "selection_json_sha256": digest(selection_json),
        "checkpoint": str(cli.checkpoint.resolve()), "checkpoint_args": vars(checkpoint.args),
        "timings": timings, "evaluation": evaluation,
        "physics_protocol": physics, "physics_calibration": calibration,
        "action_bank_physics_protocol": action_bank_protocol,
        "total_integration_transitions": cli.episodes*1000+physics["environment_transitions"]+physics["replay_validation_transitions"]
            +action_bank_protocol.get("environment_transitions", 0)+action_bank_protocol.get("replay_validation_transitions", 0),
        "valid_derivative_queries": int(probe_arrays["query_valid"].sum()),
        "excluded_small_step_queries": int((~probe_arrays["query_valid"]).sum()),
        "states": [{"age": state["age"], "episode_id": state["episode_id"], "normalization_row": state["row"],
                    "raw_observation": state["obs"], "environment_rng_state": state["rng"]} for state in states],
        "tail_value_integration": {"method": "exact polynomial Beta moments" if checkpoint.posterior is not None else "fixed Sobol inverse-Beta samples",
                                   "samples": None if checkpoint.posterior is not None else cli.value_samples},
        "limitations": [
            "128 continuation replicates do not create 128 independent state clusters: source-episode uncertainty still has only the selected source episodes.",
            "Own-behavior collection uses frozen evaluation normalizers; it is not the identical updating-normalizer training occupancy. Explicit external bank reuse is only a fixed-state sensitivity audit.",
            "Finite H512 has a remaining tail weight gamma^512; its returns are independent evidence but not exact infinite-horizon Q values.",
            "Critic-bootstrapped tails share the model under audit and are sensitivity checks rather than independent truth.",
            "Model-preselected mean-change/minimum-curvature directions are decision-relevant targeted probes, not a random representative sample of all action directions.",
            "The mean-change direction holds normalization fixed and measures the saved actor-network change, not the full training occupancy/normalizer change.",
        ],
    }
    save_json(cli.out_dir/f"{cli.prefix}_mechanism.json", report)
    np.savez_compressed(cli.out_dir/f"{cli.prefix}_mechanism_arrays.npz", **probe_arrays, **direction_arrays,
                        **heldout, **physics_arrays, **predictions, **calibration_arrays, **action_bank_arrays)
    print(json.dumps({"out_dir": str(cli.out_dir), "policy_source": cli.policy_source,
                      "source_episode_clusters": len(np.unique(episode_ids)),
                      "integration_transitions": report["total_integration_transitions"],
                      "wall_seconds": time.perf_counter()-start}), flush=True)


if __name__ == "__main__":
    main()
