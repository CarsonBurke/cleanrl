"""Audit a frozen SALE/Q checkpoint; queue this CUDA workload through mlq.

The head covariance is a conditional, frozen-feature Huber sandwich diagnostic.
It is not a posterior over SALE, a bound on Bellman bias, or twin disagreement.
Counterfactual returns must come from the same checkpoint policy.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import fields
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributions import Beta

from cleanrl.shared.rollout_graph import graph_compile
from cleanrl.shared.runtime import configure_runtime


def summary(values):
    x = np.asarray(values, dtype=np.float64).ravel()
    x = x[np.isfinite(x)]
    if not x.size:
        return {"n": 0}
    return {"n": int(x.size), "mean": float(x.mean()), "std": float(x.std()),
            "min": float(x.min()), "q05": float(np.quantile(x, .05)),
            "median": float(np.median(x)), "q95": float(np.quantile(x, .95)),
            "max": float(x.max())}


def cpu(x):
    return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)


def scalar(x):
    return float(x.detach().cpu()) if isinstance(x, torch.Tensor) else float(x)


def first(mapping, *names, required=True):
    for name in names:
        if name in mapping:
            return mapping[name]
    if required:
        raise KeyError(f"Missing required checkpoint field; expected one of {names}")
    return None


def tensor(x, *, dtype=torch.float32):
    return torch.as_tensor(x, device="cuda", dtype=dtype)


def flatten_rows(x):
    return x.flatten(0, 1) if x.ndim >= 3 else x


def head_features(agent, observations, actions, route="full"):
    zs = agent.fixed_encoder.zs(observations)
    zsa = agent.fixed_encoder.zsa(zs, actions)
    if route == "direct":
        zsa = zsa.detach()
    raw_action = actions.detach() if route == "sale" else actions
    hidden = agent.critic.features(observations, raw_action, zsa, zs)
    bias = torch.ones_like(hidden[..., :1])
    return torch.cat((hidden, bias), -1)


def joint_features(agent, observations, actions, route="full"):
    h = head_features(agent, observations, actions, route)
    # Q_mean = [h1,h2] @ [w1,w2]/2. The covariance uses both heads jointly.
    return h.transpose(0, 1).flatten(1)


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


def behavior_policy_agent(agent, checkpoint):
    prefit = checkpoint.get("prefit") or {}
    if not checkpoint.get("prefit_matches_audit", False) or "actor" not in prefit:
        return None
    matching = copy.deepcopy(agent)
    matching.actor.load_state_dict(prefit["actor"])
    matching.requires_grad_(False)
    return matching


def rank_summary(covariance):
    raw_eigen = torch.linalg.eigvalsh(covariance.double())
    eigen = raw_eigen.clamp_min(0)
    raw_total = eigen.sum()
    total = raw_total.clamp_min(1e-30)
    probability = eigen / total
    return {"trace": scalar(raw_total), "largest_eigenvalue": scalar(eigen[-1]),
            "raw_min_eigenvalue": scalar(raw_eigen[0]),
            "negative_eigenvalue_count": int((raw_eigen < 0).sum().cpu()),
            "negative_eigenvalue_absolute_sum": scalar(raw_eigen.clamp_max(0).abs().sum()),
            "participation_rank": scalar(raw_total.square()/eigen.square().sum().clamp_min(1e-30)),
            "entropy_rank": scalar(torch.where(raw_total > 0, (-(probability*probability.clamp_min(1e-30).log()).sum()).exp(), 0.)),
            "stable_rank": scalar(raw_total/eigen[-1].clamp_min(1e-30)),
            "eigenvalues": cpu(eigen), "raw_eigenvalues": cpu(raw_eigen)}


@torch.no_grad()
def huber_head_covariance(features, residuals, clusters, delta, precision, weights=None):
    """Joint Huber M-estimator sandwich, including shared-episode cross-head scores.

    Inputs are features[2,N,D], residuals[N,2]. Weights describe an empirical
    population distribution. Resampled LAP histories already encode sampling
    frequency and must NOT be weighted by their probabilities a second time.
    """
    h = features.double()
    error = residuals.T.double()
    n, width = h.shape[1:]
    weight = torch.ones(n, device=h.device, dtype=h.dtype) if weights is None else weights.double()
    weight = weight*n/weight.sum()
    _, group = torch.unique(clusters, return_inverse=True)
    groups = int(group.max().cpu()) + 1
    identity = torch.eye(width, device=h.device, dtype=h.dtype)
    inverses, influences, scores, corrections = [], [], [], []
    for member in range(2):
        inlier = (error[member].abs() < delta).double()
        bread = h[member].T @ ((weight*inlier).unsqueeze(-1)*h[member]) + precision*identity
        inverse = torch.linalg.solve(bread, identity)
        score = torch.zeros(groups, width, device=h.device, dtype=h.dtype)
        score.index_add_(0, group, h[member]*(weight*error[member].clamp(-delta, delta)).unsqueeze(-1))
        inverses.append(inverse)
        influences.append(score @ inverse.T)
        scores.append(score)
        corrections.append(-inverse @ score.sum(0))
    influence = torch.cat(influences, -1)
    correction = groups/max(1, groups-1) * n/max(1, n-width)
    covariance = correction*(influence.T @ influence)
    # A unit-scale random prior sensitivity is explicit, not inferred from TD noise.
    for member, inverse in enumerate(inverses):
        section = slice(member*width, (member+1)*width)
        covariance[section, section] += precision*(inverse @ inverse.T)
    covariance = .5*(covariance+covariance.T)
    score_all = torch.cat(scores, -1)
    mean_score = score_all.sum(0)/n
    score_standard_error_norm = (correction*score_all.square().sum()/n**2).sqrt()
    return covariance, {
        "rows": n, "unique_episode_clusters": groups, "head_width_with_bias": width,
        "bread_inlier_fraction_per_head": cpu((error.abs() < delta).double().mean(1)),
        "objective_weight_ess": scalar(weight.sum().square()/weight.square().sum()),
        "gradient_to_cluster_noise_norm": scalar(mean_score.norm()/score_standard_error_norm.clamp_min(1e-30)),
        "score_equilibrium_assumption": "Large gradient/noise ratio warns that a stationary-head M-estimator approximation is poor.",
        "prior_precision": precision, "prior_scale": "unit coefficient variance before precision",
        "frozen_feature_newton_correction": torch.stack(corrections),
        "newton_correction_sign": "Negative inverse-bread times gradient score; a proposed parameter update, not the positive gradient.",
        "scope": "Frozen-feature, frozen-target, frozen-sampling-distribution conditional approximation; not total epistemic uncertainty.",
    }


@torch.no_grad()
def frozen_head_irls(features, targets, initial, delta, precision, steps=12):
    """Diagnostic refit only: never replaces the checkpoint or its acting policy."""
    h, y, center = features.double(), targets.double(), initial.double()
    fitted = center.clone()
    eye = torch.eye(h.shape[-1], device=h.device, dtype=h.dtype)
    movement = []
    for _ in range(steps):
        previous = fitted.clone()
        for member in range(2):
            error = h[member] @ fitted[member]-y
            weight = (delta/error.abs().clamp_min(delta))
            information = h[member].T @ (weight[:, None]*h[member])+precision*eye
            rhs = h[member].T @ (weight*y)+precision*center[member]
            fitted[member] = torch.linalg.solve(information, rhs)
        movement.append((fitted-previous).norm())
    before = torch.einsum("mnd,md->nm", h, center)-y[:, None]
    after = torch.einsum("mnd,md->nm", h, fitted)-y[:, None]
    def huber_value(error):
        absolute = error.abs()
        return torch.where(absolute < delta, .5*absolute.square(), delta*(absolute-.5*delta)).sum()
    return fitted, {
        "iterations": steps, "total_coefficient_movement_norm": scalar((fitted-center).norm()),
        "relative_coefficient_movement": scalar((fitted-center).norm()/center.norm().clamp_min(1e-30)),
        "final_iteration_movement_norm": scalar(movement[-1]),
        "before_td_mse_per_head": cpu(before.square().mean(0)),
        "after_td_mse_per_head": cpu(after.square().mean(0)),
        "standard_huber_plus_ridge_before": scalar(huber_value(before)),
        "standard_huber_plus_ridge_after": scalar(huber_value(after)+.5*precision*(fitted-center).square().sum()),
        "objective_note": "Continuous standard Huber has the same training gradient as the author's thresholded TD7 value away from the threshold. Raw TD7 loss values differ by an outlier-dependent constant.",
        "scope": "Frozen-feature diagnostic Huber head refit around existing weights; no checkpoint or policy change and no performance claim.",
    }


def load_agent(checkpoint, module_name):
    module = importlib.import_module(module_name)
    trained_implementation = checkpoint.get("implementation_sha256")
    loaded_implementation = hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    if trained_implementation is not None and trained_implementation != loaded_implementation:
        raise ValueError("Loaded model implementation does not match the implementation SHA recorded at training startup")
    saved_args = checkpoint["args"]
    if not isinstance(saved_args, dict):
        saved_args = vars(saved_args)
    valid = {x.name for x in fields(module.Args)}
    args = module.Args(**{k: v for k, v in saved_args.items() if k in valid})
    state = checkpoint["agent"]
    low = cpu(state["action_low"])
    high = cpu(state["action_high"])
    dimension = state["actor.0.weight"].shape[1]
    spaces = SimpleNamespace(
        single_action_space=gym.spaces.Box(low, high, dtype=np.float32),
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (dimension,), np.float32),
    )
    agent = module.Agent(spaces, args).cuda()
    agent.load_state_dict(state)
    agent.requires_grad_(False)
    return module, args, agent


def dataset_from_checkpoint(checkpoint, limit):
    history = checkpoint.get("training_history")
    audit = checkpoint.get("audit_batch")
    if checkpoint.get("counters", {}).get("critic_updates") == 0 or checkpoint.get("history_valid") is False:
        history = None
    if history and all(k in history for k in ("observations", "targets")):
        source, source_name = history, "resampled_training_history"
    elif audit:
        source, source_name = audit, "current_rollout"
    else:
        raise ValueError("Checkpoint has neither usable training_history nor audit_batch")
    observations = flatten_rows(tensor(first(source, "observations", "states")))
    native = first(source, "native_actions", required=False)
    if native is not None:
        actions = 2*flatten_rows(tensor(native))-1
    else:
        actions = flatten_rows(tensor(first(source, "physical_actions", "actions")))
    targets = first(source, "targets", "td_targets", required=False)
    clusters = first(source, "clusters", "episode_ids", required=False)
    if clusters is None:
        raise ValueError("Episode cluster IDs are required; IID standard errors would be misleading")
    clusters = tensor(clusters, dtype=torch.long).flatten()
    # Keep temporal coverage instead of silently using only the final short window.
    position = torch.linspace(0, observations.shape[0]-1, min(limit, observations.shape[0]), device="cuda").long()
    result = {"observations": observations[position], "actions": actions[position],
              "clusters": clusters[position], "source": source_name,
              "rows_available": observations.shape[0], "positions": position}
    if targets is not None:
        result["targets"] = tensor(targets).reshape(-1)[position]
    probabilities = first(source, "probabilities", "sampling_probabilities", required=False)
    if probabilities is not None:
        result["sampling_probabilities"] = tensor(probabilities).flatten()[position]
    result["source_mapping"] = source
    return result


@torch.no_grad()
def batched_features(agent, observations, actions, chunk=2048):
    def extract(s, a):
        zs = agent.fixed_encoder.zs(s)
        hidden = agent.critic.features(s, a, agent.fixed_encoder.zsa(zs, a), zs)
        augmented = torch.cat((hidden, torch.ones_like(hidden[..., :1])), -1)
        prediction = torch.cat((agent.critic.q3(hidden[0]), agent.critic.q6(hidden[1])), -1)
        return augmented, prediction
    features_fn = graph_compile(extract)
    pieces = [tuple(value.clone() for value in features_fn(s, a))
              for s, a in zip(observations.split(chunk), actions.split(chunk))]
    return torch.cat([item[0] for item in pieces], 1), torch.cat([item[1] for item in pieces])


def derivative_audit(agent, observations, actions, covariance, count):
    indices = torch.linspace(0, observations.shape[0]-1, min(count, observations.shape[0]), device="cuda").long()
    states, acts = observations[indices], actions[indices]
    coefficients = head_parameters(agent).flatten().detach()/2

    jacobian, hessian, tangent_fn = manual_q_geometry(agent, states, acts)
    gradients = torch.einsum("bpd,p->bd", jacobian, coefficients)
    # Joint features are unscaled; the mean-Q contrast uses 1/2 for each head.
    mean_jacobian = jacobian.double()/2
    gradient_variance = torch.einsum("bpd,pq,bqd->bd", mean_jacobian, covariance, mean_jacobian)
    gradient_se = gradient_variance.clamp_min(0).sqrt()
    eigenvalues, eigenvectors = torch.linalg.eigh(hessian)
    directions = torch.cat((torch.eye(acts.shape[1], device="cuda")[None].expand(len(acts), -1, -1),
                            eigenvectors[..., :1].transpose(-1, -2)), 1)

    second = []
    for direction in directions.unbind(1):
        second.append(tangent_fn(states, acts, direction)[2].detach())
    second = torch.stack(second, 1)
    curvature = torch.einsum("bkp,p->bk", second, coefficients)
    mean_second = second.double()/2
    curvature_variance = torch.einsum("bkp,pq,bkq->bk", mean_second, covariance, mean_second)
    curvature_se = curvature_variance.clamp_min(0).sqrt()

    route_gradients = {}
    for route in ("direct", "sale"):
        fn = graph_compile(lambda s, a, d: manual_feature_tangents(agent, s, a, d, route))
        pieces = []
        for direction in torch.eye(acts.shape[-1], device="cuda", dtype=acts.dtype):
            first = fn(states, acts, direction[None].expand_as(acts))[1].detach()
            pieces.append((first*coefficients).sum(-1))
        route_gradients[route] = torch.stack(pieces, -1)
    routing_error = gradients-route_gradients["direct"]-route_gradients["sale"]

    q_fn = graph_compile(lambda s, a: (joint_features(agent, s, a)*coefficients).sum(-1))
    finite_gradient, finite_curvature, actual_steps = [], [], []
    center = q_fn(states, acts).detach()
    for dimension in range(acts.shape[-1]):
        plus, minus = acts.clone(), acts.clone()
        plus[:, dimension] = (plus[:, dimension]+1e-3).clamp(max=1-1e-6)
        minus[:, dimension] = (minus[:, dimension]-1e-3).clamp(min=-1+1e-6)
        hp, hm = plus[:, dimension]-acts[:, dimension], acts[:, dimension]-minus[:, dimension]
        qp, qm = q_fn(states, plus).detach(), q_fn(states, minus).detach()
        finite_gradient.append((hm.square()*(qp-center)+hp.square()*(center-qm))/(hp*hm*(hp+hm)))
        finite_curvature.append(2*((qp-center)/hp-(center-qm)/hm)/(hp+hm))
        actual_steps.append(torch.stack((hm, hp), -1))
    fd_gradient = torch.stack(finite_gradient, -1)
    fd_curvature = torch.stack(finite_curvature, -1)
    data = {"derivative_observations": states, "derivative_actions": acts,
            "action_gradient": gradients, "action_gradient_se": gradient_se,
            "action_gradient_variance_raw": gradient_variance,
            "action_hessian": hessian, "action_hessian_eigenvalues": eigenvalues,
            "curvature_directions": directions, "directional_curvature": curvature,
            "directional_curvature_se": curvature_se, "feature_action_jacobian": jacobian,
            "directional_curvature_variance_raw": curvature_variance,
            "feature_directional_second": second, "direct_action_gradient": route_gradients["direct"],
            "sale_action_gradient": route_gradients["sale"], "finite_difference_gradient": fd_gradient,
            "finite_difference_curvature": fd_curvature, "finite_difference_steps": torch.stack(actual_steps, 1)}
    result = {
        "states": len(states), "gradient_norm": summary(cpu(gradients.norm(dim=-1))),
        "sale_gradient_norm": summary(cpu(route_gradients["sale"].norm(dim=-1))),
        "direct_gradient_norm": summary(cpu(route_gradients["direct"].norm(dim=-1))),
        "sale_direct_cosine": summary(cpu(F.cosine_similarity(route_gradients["sale"], route_gradients["direct"], dim=-1))),
        "routing_additivity_max_error": scalar(routing_error.abs().max()),
        "gradient_fd_absolute_error": summary(cpu((fd_gradient-gradients).abs())),
        "curvature_fd_absolute_error": summary(cpu((fd_curvature-hessian.diagonal(dim1=-2, dim2=-1)).abs())),
        "finite_difference_note": "FP32 second differences at 1e-3 can lose precision; raw values are exported, not silently treated as ground truth.",
        "gradient_signal_to_conditional_se": summary(cpu(gradients.abs()/gradient_se.clamp_min(1e-12))),
        "curvature_signal_to_conditional_se": summary(cpu(curvature.abs()/curvature_se.clamp_min(1e-12))),
        "negative_curvature_fraction": scalar((curvature < 0).float().mean()),
        "gradient_negative_projected_variance_count": int((gradient_variance < 0).sum().cpu()),
        "curvature_negative_projected_variance_count": int((curvature_variance < 0).sum().cpu()),
        "minimum_gradient_projected_variance_raw": scalar(gradient_variance.min()),
        "minimum_curvature_projected_variance_raw": scalar(curvature_variance.min()),
        "negative_variance_note": "SE display clamps roundoff negatives to zero; raw projected variances and covariance eigenvalues are exported. Material negative values invalidate an uncertainty interpretation.",
        "derivative_method": "Compiled exact Linear/ELU/AvgL1 first/second tangents; scalar Hessian uses diagonal and polarization directions. No nested forward/reverse AD compiler dependency.",
        "negative_curvature_interval_excludes_zero_fraction": scalar((curvature+1.96*curvature_se < 0).float().mean()),
    }
    return result, data


def precision_audit(agent, observations, actions, count=64):
    """Same frozen weights in CUDA FP32/FP64; this diagnoses roundoff, not truth."""
    n = min(count, len(observations))
    s, a = observations[:n], actions[:n]
    double = copy.deepcopy(agent).double().requires_grad_(False)
    q32_fn = graph_compile(lambda x, u: agent.q_values(x, u).mean(-1))
    q64_fn = graph_compile(lambda x, u: double.q_values(x, u).mean(-1))
    q32, q64 = q32_fn(s, a).detach(), q64_fn(s.double(), a.double()).detach()
    ulp = torch.nextafter(q32, torch.full_like(q32, float("inf")))-q32
    center = torch.zeros_like(a)
    contrast32 = q32-q32_fn(s, center).detach()
    contrast64 = q64-q64_fn(s.double(), center.double()).detach()

    jacobian32, _, _ = manual_q_geometry(agent, s, a)
    jacobian64, hessian64, _ = manual_q_geometry(double, s.double(), a.double())
    gradient32 = (jacobian32*(head_parameters(agent).flatten()/2)[None, :, None]).sum(1)
    gradient64 = (jacobian64*(head_parameters(double).flatten()/2)[None, :, None]).sum(1)
    fd_report, fd_arrays = {}, {}
    for step in (.01, .001, .0001):
        curvatures = []
        for dimension in range(a.shape[-1]):
            plus, minus = a.double().clone(), a.double().clone()
            plus[:, dimension] = (plus[:, dimension]+step).clamp(max=1-1e-7)
            minus[:, dimension] = (minus[:, dimension]-step).clamp(min=-1+1e-7)
            hp, hm = plus[:, dimension]-a[:, dimension], a[:, dimension]-minus[:, dimension]
            qp, qm = q64_fn(s.double(), plus).detach(), q64_fn(s.double(), minus).detach()
            curvatures.append(2*((qp-q64)/hp-(q64-qm)/hm)/(hp+hm))
        fd = torch.stack(curvatures, -1)
        fd_report[str(step)] = summary(cpu((fd-hessian64.diagonal(dim1=-2, dim2=-1)).abs()))
        fd_arrays[f"fp64_finite_curvature_{step}"] = fd
    contrast_rms = contrast64.square().mean().sqrt()
    report = {
        "states": n, "q_fp32_vs_fp64_absolute_error": summary(cpu((q32.double()-q64).abs())),
        "action_contrast_fp32_vs_fp64_absolute_error": summary(cpu((contrast32.double()-contrast64).abs())),
        "action_gradient_fp32_vs_fp64_absolute_error": summary(cpu((gradient32.double()-gradient64).abs())),
        "q_ulp": summary(cpu(ulp)), "q_ulp_to_zero_action_contrast_rms": summary(cpu(ulp/contrast_rms.clamp_min(1e-30))),
        "fp64_curvature_fd_absolute_error_by_physical_step": fd_report,
        "scope": "Diagnostic CUDA double copy of identical checkpoint weights. Numerical agreement does not establish correct Q values; finite scales can cross activation/norm kinks.",
    }
    return report, {"q_float32": q32, "q_float64": q64, "q_ulp": ulp,
                    "contrast_float32": contrast32, "contrast_float64": contrast64,
                    "gradient_float32": gradient32, "gradient_float64": gradient64,
                    "hessian_float64": hessian64, **fd_arrays}


@torch.no_grad()
def latent_audit(agent, observations, next_observations, actions):
    result, arrays = {}, {}
    representations = {}
    for name in ("encoder", "fixed_encoder", "fixed_encoder_target"):
        encoder = getattr(agent, name)
        fn = graph_compile(lambda s: encoder.zs(s))
        zs, next_zs = fn(observations).clone(), fn(next_observations).clone()
        zsa_fn = graph_compile(lambda z, a: encoder.zsa(z, a))
        prediction = zsa_fn(zs, actions).clone()
        centered = zs-zs.mean(0)
        covariance = centered.double().T @ centered.double()/max(1, len(zs)-1)
        rank = rank_summary(covariance)
        arrays[f"{name}_latent_eigenvalues"] = rank.pop("eigenvalues")
        arrays[f"{name}_latent_raw_eigenvalues"] = rank.pop("raw_eigenvalues")
        prediction_mse = (prediction-next_zs).square().mean()
        persistence = (zs-next_zs).square().mean()
        constant = (next_zs-next_zs.mean(0)).square().mean()
        result[name] = {**rank, "per_feature_std": summary(cpu(zs.std(0))),
                        "row_mean_abs": summary(cpu(zs.abs().mean(-1))),
                        "prediction_mse": scalar(prediction_mse),
                        "persistence_mse": scalar(persistence), "mean_predictor_mse": scalar(constant),
                        "skill_vs_persistence": scalar(1-prediction_mse/persistence.clamp_min(1e-30)),
                        "skill_vs_mean": scalar(1-prediction_mse/constant.clamp_min(1e-30))}
        representations[name] = zs
    for reference in ("encoder", "fixed_encoder_target"):
        difference = representations[reference]-representations["fixed_encoder"]
        result[f"{reference}_minus_fixed"] = {
            "relative_l2": scalar(difference.norm()/representations["fixed_encoder"].norm().clamp_min(1e-30)),
            "row_cosine": summary(cpu(F.cosine_similarity(representations[reference], representations["fixed_encoder"], dim=-1)))}
    return result, arrays


def parameter_metrics(module, gradients, before=None):
    result = {}
    for (name, parameter), gradient in zip(module.named_parameters(), gradients):
        if gradient is None:
            result[name] = {"gradient_absent": True}
            continue
        row = {"parameter_norm": scalar(parameter.norm()), "gradient_norm": scalar(gradient.norm()),
               "gradient_rms": scalar(gradient.square().mean().sqrt())}
        if before is not None and name in before:
            movement = parameter.detach()-before[name].to(parameter)
            row.update({"movement_norm": scalar(movement.norm()),
                        "movement_vs_negative_gradient_cosine": scalar(F.cosine_similarity(movement.flatten(), -gradient.flatten(), dim=0))})
        result[name] = row
    return result


def optimizer_snapshot(checkpoint, name, *, prefit=False):
    source = checkpoint.get("prefit", {}) if prefit else checkpoint
    return source.get("optimizers", {}).get(name) if source else None


def saved_gradient_rule(args, checkpoint, name):
    """Resolve optimizer behavior from saved evidence; old versions clipped all."""
    argument_rule = args.get(f"{name}_gradient_rule") if isinstance(args, dict) else getattr(args, f"{name}_gradient_rule", None)
    rules = checkpoint.get("gradient_rules", {})
    if not isinstance(rules, dict):
        raise ValueError("Checkpoint gradient_rules must be a mapping")
    recorded_rule = rules.get(name)
    if recorded_rule is not None and argument_rule is not None and recorded_rule != argument_rule:
        raise ValueError(f"{name} gradient rule mismatch: checkpoint={recorded_rule}, args={argument_rule}")
    rule = (recorded_rule if recorded_rule is not None else
            argument_rule if argument_rule is not None else "global_l2_clip")
    if rule not in ("global_l2_clip", "unclipped_td7"):
        raise ValueError(f"Unknown {name} gradient rule: {rule}")
    limit = args.get("max_grad_norm", .5) if isinstance(args, dict) else getattr(args, "max_grad_norm", .5)
    recorded_limit = rules.get(f"{name}_max_grad_norm")
    if rule == "global_l2_clip":
        if recorded_limit is not None and not math.isclose(float(recorded_limit), float(limit), rel_tol=1e-8, abs_tol=1e-12):
            raise ValueError(f"{name} gradient clipping limit mismatch: checkpoint={recorded_limit}, args={limit}")
        if not math.isfinite(float(limit)) or limit <= 0:
            raise ValueError(f"Invalid {name} gradient clipping limit: {limit}")
    return rule, float(limit)


def apply_gradient_rule(parameters, rule, limit):
    """Apply precisely the critic/encoder rule, returning actual applied norms."""
    active = tuple(p for p in parameters if p.grad is not None)
    raw_norm = torch.stack([p.grad.detach().square().sum() for p in active]).sum().sqrt()
    if rule == "global_l2_clip":
        torch.nn.utils.clip_grad_norm_(active, limit, foreach=True)
    elif rule != "unclipped_td7":
        raise ValueError(f"Unknown gradient rule: {rule}")
    applied_norm = torch.stack([p.grad.detach().square().sum() for p in active]).sum().sqrt()
    multiplier = (torch.ones_like(raw_norm) if rule == "unclipped_td7"
                  else torch.where(raw_norm > 0, applied_norm/raw_norm.clamp_min(1e-30), torch.ones_like(raw_norm)))
    return raw_norm, applied_norm, multiplier


def gradient_rule_contracts():
    # Existing moments matter: fresh Adam's first step is nearly scale invariant
    # and would miss the optimizer-geometry error this contract targets.
    gradients, moments, deltas = {}, {}, {}
    initial_moment = torch.tensor([.7, -.4], device="cuda")
    initial_second = torch.tensor([.8, .3], device="cuda")
    for rule in ("global_l2_clip", "unclipped_td7"):
        parameter = torch.nn.Parameter(torch.tensor([1., -2.], device="cuda"))
        optimizer = torch.optim.Adam([parameter], lr=.1, betas=(.8, .9), fused=True)
        optimizer.state[parameter] = {"step": torch.tensor(3., device="cuda"),
                                      "exp_avg": initial_moment.clone(), "exp_avg_sq": initial_second.clone()}
        parameter.grad = torch.tensor([3., 4.], device="cuda")
        before = parameter.detach().clone()
        raw, applied, multiplier = apply_gradient_rule((parameter,), rule, .5)
        expected_gradient = parameter.grad.detach().clone()
        optimizer.step()
        torch.testing.assert_close(optimizer.state[parameter]["exp_avg"], .8*initial_moment+.2*expected_gradient)
        torch.testing.assert_close(optimizer.state[parameter]["exp_avg_sq"], .9*initial_second+.1*expected_gradient.square())
        torch.testing.assert_close(raw, torch.tensor(5., device="cuda"))
        expected_norm = .5 if rule == "global_l2_clip" else 5.
        torch.testing.assert_close(applied, torch.tensor(expected_norm, device="cuda"), atol=1e-6, rtol=1e-5)
        if rule == "unclipped_td7":
            torch.testing.assert_close(multiplier, torch.ones_like(multiplier), atol=0, rtol=0)
        gradients[rule] = expected_gradient
        moments[rule] = optimizer.state[parameter]["exp_avg"].clone()
        deltas[rule] = parameter.detach()-before
    assert not torch.allclose(moments["global_l2_clip"], moments["unclipped_td7"])
    assert not torch.allclose(deltas["global_l2_clip"], deltas["unclipped_td7"])
    assert saved_gradient_rule({"max_grad_norm": .5}, {}, "critic") == ("global_l2_clip", .5)
    assert saved_gradient_rule({"critic_gradient_rule": "unclipped_td7"}, {"gradient_rules": {"critic": "unclipped_td7"}}, "critic")[0] == "unclipped_td7"
    for args, checkpoint in (({"critic_gradient_rule": "invalid"}, {}),
                             ({"critic_gradient_rule": "unclipped_td7"}, {"gradient_rules": {"critic": "global_l2_clip"}})):
        try:
            saved_gradient_rule(args, checkpoint, "critic")
        except ValueError:
            pass
        else:
            raise AssertionError("Unknown/mismatched saved gradient rule was accepted")
    return ["saved critic/encoder clipping dispatch and mismatch rejection", "unclipped versus clipped CUDA Adam moments and movement with preexisting moments and gradient norm5"]


def virtual_adam_audit(agent, args, checkpoint, data, limit):
    """One-step counterfactuals with recorded Adam moments, separate from actual deltas."""
    n = min(limit, len(data["observations"]))
    observations, actions = data["observations"][:n], data["actions"][:n]
    targets = data["targets"][:n]
    result, arrays = {}, {}
    source = data["source_mapping"]
    next_raw = first(source, "next_observations", required=False)
    next_observations = None
    if next_raw is not None:
        next_observations = flatten_rows(tensor(next_raw))[data["positions"][:n]]
    for name in ("critic", "encoder"):
        gradient_rule, clip_limit = saved_gradient_rule(args, checkpoint, name)
        state = optimizer_snapshot(checkpoint, name)
        if state is None:
            result[name] = {"available": False, "reason": "Optimizer state missing; fresh Adam is not a historical substitute."}
            continue
        if name == "encoder" and next_observations is None:
            result[name] = {"available": False, "reason": "Next-state inputs unavailable."}
            continue
        working = copy.deepcopy(agent).requires_grad_(False)
        network = getattr(working, name).requires_grad_(True)
        parameters = tuple(network.parameters())
        before = {k: value.detach().clone() for k, value in network.named_parameters()}
        optimizer = torch.optim.Adam(parameters, lr=getattr(args, f"{name}_lr"), fused=True)
        optimizer.load_state_dict(copy.deepcopy(state))
        if name == "critic":
            def objective(s, a, y):
                prediction = working.q_values(s, a)
                absolute = (prediction-y[:, None]).abs()
                return torch.where(absolute < args.min_priority, .5*absolute.square(), args.min_priority*absolute).sum(-1).mean()
            loss_fn = graph_compile(objective)
            loss = loss_fn(observations, actions, targets)
        else:
            def objective(s, a, ns):
                target = working.encoder.zs(ns).detach()
                predicted = working.encoder.zsa(working.encoder.zs(s), a)
                return (predicted-target).square().mean()
            loss_fn = graph_compile(objective)
            loss = loss_fn(observations, actions, next_observations)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        raw_gradients = [p.grad.detach().clone() if p.grad is not None else None for p in parameters]
        raw_norm, applied_norm, clip_multiplier = apply_gradient_rule(parameters, gradient_rule, clip_limit)
        applied_gradient = torch.cat([p.grad.detach().flatten() for p in parameters if p.grad is not None])
        previous_moment = torch.cat([optimizer.state.get(p, {}).get("exp_avg", torch.zeros_like(p)).detach().clone().flatten()
                                     for p in parameters if p.grad is not None])
        beta1 = optimizer.param_groups[0]["betas"][0]
        mixed_moment = beta1*previous_moment+(1-beta1)*applied_gradient
        active = applied_gradient.abs() > 1e-12
        opposed = mixed_moment*applied_gradient < 0
        optimizer.step()
        flat_gradient = torch.cat([g.flatten() for g in raw_gradients if g is not None])
        movement = torch.cat([(p.detach()-before[k]).flatten() for k, p in network.named_parameters()])
        result[name] = {
            "available": True, "rows": n, "loss": scalar(loss),
            "preclip_gradient_norm": scalar(raw_norm), "applied_gradient_norm": scalar(applied_norm),
            "gradient_rule": gradient_rule, "gradient_clip_limit": clip_limit if gradient_rule == "global_l2_clip" else None,
            "clip_multiplier": scalar(clip_multiplier),
            "virtual_adam_delta_norm": scalar(movement.norm()),
            "virtual_delta_vs_negative_gradient_cosine": scalar(F.cosine_similarity(movement, -flat_gradient, dim=0)),
            "momentum_to_current_gradient_component_norm_ratio": scalar((beta1*previous_moment).norm()/((1-beta1)*applied_gradient).norm().clamp_min(1e-30)),
            "active_coordinates_momentum_opposes_current_gradient_fraction": scalar(opposed[active].float().mean()) if active.any() else None,
            "gradient_energy_in_opposed_coordinates_fraction": scalar(applied_gradient[opposed].square().sum()/applied_gradient.square().sum().clamp_min(1e-30)),
            "per_parameter": parameter_metrics(network, raw_gradients, before),
            "fixed_encoder_parameter_gradients_present": any(p.grad is not None for p in working.fixed_encoder.parameters()),
            "scope": "Cloned one-step Adam counterfactual at post-burst checkpoint parameters and moments on a specified historical-data subset. NOT a historical optimizer-step reconstruction.",
        }
        arrays[f"{name}_virtual_raw_gradient"] = flat_gradient
        arrays[f"{name}_virtual_applied_gradient"] = applied_gradient
        arrays[f"{name}_virtual_adam_delta"] = movement
    return result, arrays


@torch.no_grad()
def representation_jump_audit(agent, checkpoint, observations, actions):
    prefit = checkpoint.get("prefit") or {}
    old = prefit.get("fixed_encoder")
    if old is None:
        return {"available": False, "reason": "No pre-fit fixed encoder snapshot"}
    old_encoder = copy.deepcopy(agent.fixed_encoder)
    old_encoder.load_state_dict(old)
    center = torch.zeros_like(actions)
    def evaluate(encoder, a):
        zs = encoder.zs(observations)
        return agent.critic(observations, a, encoder.zsa(zs, a), zs).mean(-1)
    before = evaluate(old_encoder, actions)
    after = evaluate(agent.fixed_encoder, actions)
    before_contrast = before-evaluate(old_encoder, center)
    after_contrast = after-evaluate(agent.fixed_encoder, center)
    return {
        "available": True,
        "q_jump_same_current_critic": summary(cpu(after-before)),
        "action_contrast_jump_same_current_critic": summary(cpu(after_contrast-before_contrast)),
        "contrast_correlation": scalar(torch.corrcoef(torch.stack((before_contrast, after_contrast)))[0, 1]),
        "actor_refresh_kl": 0.,
        "actor_refresh_note": "State-only actor has no encoder input, so an encoder swap alone cannot change this policy.",
        "scope": "Counterfactual swap of old/current fixed encoders while holding the current critic fixed; not the exact historical instantaneous jump at refresh.",
    }


@torch.no_grad()
def beta_direction_uncertainty(agent, observations, covariance, samples=256):
    """Uncertainty in Beta mean/concentration gradients, with integration MC error separate."""
    alpha, beta = agent.policy(observations)
    total = alpha+beta
    native = Beta(alpha, beta, validate_args=False).sample((samples,)).clamp(1e-6, 1-1e-6)
    n, dim = observations.shape[0], native.shape[-1]
    repeated = observations[None].expand(samples, -1, -1).reshape(samples*n, -1)
    # Keep features for projected uncertainty rather than substituting twin spread.
    all_features, _ = batched_features(agent, repeated, (2*native-1).reshape(samples*n, dim))
    phi = all_features.transpose(0, 1).flatten(1).view(samples, n, -1).double()/2
    centered_u = native.log()-torch.digamma(alpha)[None]+torch.digamma(total)[None]
    centered_complement = torch.log1p(-native)-torch.digamma(beta)[None]+torch.digamma(total)[None]
    mean_score = alpha*beta/total*(centered_u-centered_complement)
    concentration_score = alpha*centered_u+beta*centered_complement
    score = torch.cat((mean_score, concentration_score), -1).double()

    def moment(feature, policy_score):
        count = feature.shape[0]
        # Unbiased sample covariance; the analytic score expectation is zero.
        return torch.einsum("kbp,kbd->bdp", feature-feature.mean(0), policy_score-policy_score.mean(0))/(count-1)

    direction = moment(phi, score)
    weights = head_parameters(agent).flatten().double()
    gradient = direction @ weights
    variance = torch.einsum("bdp,pq,bdq->bd", direction, covariance, direction)
    centered_phi = phi-phi.mean(0)
    centered_q = centered_phi @ weights
    # Expected-state action variance; this is a fresh-MC objective, not the
    # historical minibatch with its unsaved 8-draw baseline alternatives.
    d_times_w = torch.einsum("kbp,kb->p", centered_phi, centered_q)/((samples-1)*n)
    variance_of_advantage = centered_q.square().sum()/((samples-1)*n)
    scale = variance_of_advantage.sqrt()
    denominator = scale+1e-8
    normalized_gradient = gradient/denominator
    normalized_sensitivity = (direction/denominator
                              - gradient[..., None]*d_times_w[None, None, :]
                              / (scale.clamp_min(1e-30)*denominator.square()))
    normalized_variance = torch.einsum("bdp,pq,bdq->bd", normalized_sensitivity, covariance, normalized_sensitivity)
    scale_projection = normalized_sensitivity @ weights
    expected_scale_projection = gradient*1e-8/denominator.square()
    groups = 8
    estimates, normalized_estimates = [], []
    for group_phi, group_score in zip(phi.chunk(groups), score.chunk(groups)):
        estimate = moment(group_phi, group_score) @ weights
        group_q = (group_phi-group_phi.mean(0)) @ weights
        group_scale = (group_q.square().sum()/((len(group_phi)-1)*n)).sqrt()
        estimates.append(estimate)
        normalized_estimates.append(estimate/(group_scale+1e-8))
    estimates = torch.stack(estimates)
    mc_se = estimates.std(0, unbiased=True)/math.sqrt(groups)
    normalized_mc_se = torch.stack(normalized_estimates).std(0, unbiased=True)/math.sqrt(groups)
    report = {
        "states": n, "action_draws_per_state": samples,
        "mean_parameter_gradient": summary(cpu(gradient[:, :dim])),
        "concentration_parameter_gradient": summary(cpu(gradient[:, dim:])),
        "mean_head_se": summary(cpu(variance[:, :dim].clamp_min(0).sqrt())),
        "concentration_head_se": summary(cpu(variance[:, dim:].clamp_min(0).sqrt())),
        "integration_mc_se": summary(cpu(mc_se)),
        "integration_mc_se_to_head_se": summary(cpu(mc_se/variance.clamp_min(0).sqrt().clamp_min(1e-12))),
        "concentration_negative_interval_excludes_zero_fraction": scalar((gradient[:, dim:]+1.96*variance[:, dim:].clamp_min(0).sqrt() < 0).double().mean()),
        "negative_projected_variance_count": int((variance < 0).sum().cpu()),
        "semantics": "Unnormalized critic-return-objective (in checkpoint critic reward units) logit-of-Beta-mean and log-Beta-concentration score directions at fixed state; not a Gaussian Hessian identity or directly normalized actor-update uncertainty.",
        "fresh_mc_normalized_objective": {
            "action_advantage_std": scalar(scale),
            "mean_parameter_gradient": summary(cpu(normalized_gradient[:, :dim])),
            "concentration_parameter_gradient": summary(cpu(normalized_gradient[:, dim:])),
            "conditional_head_se": summary(cpu(normalized_variance.clamp_min(0).sqrt())),
            "integration_mc_se_including_scale_estimation": summary(cpu(normalized_mc_se)),
            "integration_mc_se_method": "Approximate eight-block ratio-estimator SEM, 32 draws per block. This is not an exact SE of the pooled 256-draw ratio; denominator nonlinearity and near-zero-scale bias can matter.",
            "maximum_global_scale_derivative_error": scalar((scale_projection-expected_scale_projection).abs().max()),
            "maximum_rank_one_scale_variance": scalar(scale_projection.square().max()),
            "scope": "Propagates head uncertainty through the fresh 256-draw expected-Q score objective AND its global action-advantage std. Historical MC8 baseline actions/minibatches are not reconstructed.",
        },
    }
    return report, {"beta_direction_gradient": gradient, "beta_direction_head_se": variance.clamp_min(0).sqrt(),
                    "beta_direction_head_variance_raw": variance,
                    "beta_direction_normalized_gradient": normalized_gradient,
                    "beta_direction_normalized_head_variance_raw": normalized_variance,
                    "beta_direction_normalized_head_se": normalized_variance.clamp_min(0).sqrt(),
                    "beta_direction_normalized_head_sensitivity": normalized_sensitivity,
                    "beta_direction_normalized_integration_mc_se": normalized_mc_se,
                    "beta_direction_integration_mc_se": mc_se, "beta_direction_feature_moments": direction}


def sampling_and_targets(checkpoint, args, data):
    report = {}
    priorities = checkpoint.get("data_priorities")
    if priorities is not None:
        p = tensor(priorities).flatten()
        p = p[p > 0]
        if p.numel():
            norm = p/p.sum()
            count = max(1, math.ceil(len(p)*.01))
            report["final_active_priorities"] = {
                "active_rows": len(p), "ess": scalar(1/norm.square().sum()),
                "ess_fraction": scalar(1/(len(p)*norm.square().sum())),
                "floor_fraction": scalar((p <= args.min_priority**args.lap_alpha*(1+1e-6)).float().mean()),
                "top_one_percent_probability_mass": scalar(norm.topk(count).values.sum()),
            }
    source = data["source_mapping"]
    unclipped = first(source, "bootstrap_before_clip", required=False)
    clipped = first(source, "bootstrap_after_clip", required=False)
    if unclipped is not None and clipped is not None:
        a, b = tensor(unclipped).flatten(), tensor(clipped).flatten()
        report["historical_target_range_clip_fraction"] = scalar((a != b).float().mean())
        report["historical_target_range_absolute_change"] = summary(cpu((a-b).abs()))
    indices = first(source, "indices", required=False)
    if indices is not None:
        draw = tensor(indices, dtype=torch.long).flatten()
        report["historical_draws"] = {"draws": len(draw), "unique_transition_indices": len(torch.unique(draw)),
                                       "unique_fraction": len(torch.unique(draw))/len(draw)}
    version = first(source, "target_versions", required=False)
    if version is not None:
        v = tensor(version, dtype=torch.long).flatten()
        report["target_versions_in_history"] = cpu(torch.unique(v))
    report["historical_counter_units"] = checkpoint.get("counters", {})
    report["critic_reward_units"] = critic_reward_units(args)
    report["loss_units_note"] = f"Huber/min_priority={args.min_priority} and LAP floor/exponent operate in {critic_reward_units(args)} Q/target units. A priority floor fraction near one means LAP is effectively uniform and Huber mostly quadratic; identical numeric thresholds do not imply identical effects across reward units."
    return report


def normalizer_arrays(checkpoint):
    normalizers = checkpoint.get("normalizers", checkpoint)
    if "obs_means" in normalizers:
        means, variances, reward_variances = [cpu(normalizers[x]) for x in
                                               ("obs_means", "obs_variances", "reward_variances")]
    else:
        obs = first(normalizers, "observation", "obs", "obs_norm")
        rew = first(normalizers, "reward", "rew", "rew_norm")
        means, variances, reward_variances = cpu(obs["means"]), cpu(obs["variances"]), cpu(rew["variances"])
    return means, np.sqrt(variances+1e-8), np.sqrt(reward_variances+1e-8)


@torch.no_grad()
def critic_reward_units(args):
    value = args.get("critic_reward_units", "normalized") if isinstance(args, dict) else getattr(args, "critic_reward_units", "normalized")
    if value not in ("raw", "normalized"):
        raise ValueError(f"Unknown critic reward units: {value}")
    return value


def critic_reward_labels(raw_rewards, reward_scales, args):
    """Reproduce critic reward preprocessing, independently of GAE units."""
    raw = np.asarray(raw_rewards)
    return raw if critic_reward_units(args) == "raw" else np.clip(raw/np.asarray(reward_scales), -10, 10)


def matched_physics_returns(evidence, args, prefix="", metadata=None):
    """Recover consistent units from the immutable historical physics engine."""
    raw = evidence[prefix+"physics_raw_returns"]
    normalized = evidence[prefix+"physics_normalized_returns"]
    if critic_reward_units(args) == "raw":
        raw_tail_key = prefix+"physics_raw_critic_bootstrapped_returns"
        if raw_tail_key in evidence:
            tail = evidence[raw_tail_key]
        else:
            provenance = metadata or {}
            known_engine = provenance.get("engine_sha256") == "4353e028e08408d8617579cede2c0c30b3f3bacd6e1cd9efc2be01a83af6a2d1"
            known_protocol = provenance.get("tail_units_protocol") == "normalized_return_plus_discounted_critic_value"
            if not (known_engine or known_protocol):
                raise ValueError("Cannot infer raw tail units from unknown physics engine/protocol")
            # Legacy engine forms normR + gamma**H V regardless of Q units.
            tail = raw+(evidence[prefix+"physics_critic_bootstrapped_returns"]-normalized)
        return {"physics_raw_returns": raw, "physics_raw_critic_bootstrapped_returns": tail}
    return {"physics_normalized_returns": normalized,
            "physics_critic_bootstrapped_returns": evidence[prefix+"physics_critic_bootstrapped_returns"]}


def gae_reference_values(batch):
    return first(batch, "gae_values", "values", "mc_baseline", required=False)


def unit_contracts():
    scales = np.array([2., 7., .25])
    raw = np.array([8., -140., .5])
    np.testing.assert_array_equal(critic_reward_labels(raw, scales, {"critic_reward_units": "raw"}), raw)
    np.testing.assert_array_equal(critic_reward_labels(raw, scales, {}), np.clip(raw/scales, -10, 10))
    # Per-owner scales and clipping prevent an accidental global-scale shortcut.
    np.testing.assert_array_equal(critic_reward_labels(raw, scales, {}), np.array([4., -10., 2.]))
    raw_returns = np.arange(18., dtype=float).reshape(2, 1, 3, 3)
    norm_returns = raw_returns/scales[None, None, :, None]
    discounted_raw_tail = .03*np.flip(raw_returns, axis=-1)
    bank = {"physics_raw_returns": raw_returns, "physics_normalized_returns": norm_returns,
            "physics_critic_bootstrapped_returns": norm_returns+discounted_raw_tail}
    recovered = matched_physics_returns(bank, {"critic_reward_units": "raw"}, metadata={"tail_units_protocol": "normalized_return_plus_discounted_critic_value"})
    np.testing.assert_allclose(recovered["physics_raw_critic_bootstrapped_returns"], raw_returns+discounted_raw_tail)
    try:
        matched_physics_returns(bank, {"critic_reward_units": "raw"})
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown raw-tail protocol was silently accepted")
    bank["physics_raw_critic_bootstrapped_returns"] = raw_returns+discounted_raw_tail
    np.testing.assert_allclose(matched_physics_returns(bank, {"critic_reward_units": "raw"})["physics_raw_critic_bootstrapped_returns"], raw_returns+discounted_raw_tail)
    baseline = gae_reference_values({"gae_values": np.array([4., 2., -2.]), "mc_baseline": np.array([8., 14., -.5])})
    np.testing.assert_array_equal(baseline, np.array([4., 2., -2.]))
    unchanged = matched_physics_returns(bank, {})
    np.testing.assert_array_equal(unchanged["physics_normalized_returns"], norm_returns)
    np.testing.assert_array_equal(unchanged["physics_critic_bootstrapped_returns"], bank["physics_critic_bootstrapped_returns"])
    return ["per-owner raw critic reward and old normalized clipped reward units", "raw-tail reconstruction and identical legacy normalized outputs", "unknown raw-tail protocol rejected and explicit raw tail never double-converted", "normalized GAE baseline preferred over raw Q baseline"]


def regenerated_td_evaluation(agent, args, checkpoint, raw_obs, raw_next, native, raw_rewards, terminations, rows, count=4096):
    means, scales, reward_scales = normalizer_arrays(checkpoint)
    position = np.linspace(0, len(raw_obs)-1, min(count, len(raw_obs))).astype(int)
    owner = np.asarray(rows).reshape(-1).astype(int)[position]
    obs = tensor(np.clip((raw_obs[position]-means[owner])/scales[owner], -10, 10))
    ns = tensor(np.clip((raw_next[position]-means[owner])/scales[owner], -10, 10))
    action = 2*tensor(native[position])-1
    reward = tensor(critic_reward_labels(np.asarray(raw_rewards).reshape(-1)[position], reward_scales[owner], args))
    terminal = tensor(np.asarray(terminations).reshape(-1)[position])
    q_fn = graph_compile(lambda s, a: agent.q_values(s, a))
    target_fn = graph_compile(lambda s, a: agent.q_values(s, a, target=True).min(-1).values)
    policy_fn = graph_compile(agent.policy)
    alpha, beta = policy_fn(ns)
    samples, group_draws = 32, args.next_policy_samples
    draw = Beta(alpha, beta, validate_args=False).sample((samples, group_draws)).clamp(1e-6, 1-1e-6)
    flat_next = ns[None, None].expand(samples, group_draws, -1, -1).reshape(samples*group_draws*len(ns), -1)
    flat_action = (2*draw-1).reshape(samples*group_draws*len(ns), -1)
    continuation = torch.cat([target_fn(s, a).clone() for s, a in zip(flat_next.split(4096), flat_action.split(4096))]).view(samples, group_draws, len(ns)).mean(1)
    bounds = checkpoint.get("target_bounds", {})
    lower = first(bounds, "min_target", "minimum", "min", required=False)
    upper = first(bounds, "max_target", "maximum", "max", required=False)
    clipped = continuation
    if args.target_range:
        if lower is None or upper is None:
            raise ValueError("Target-range control enabled, but target bounds were not saved")
        clipped = continuation.clamp(scalar(lower), scalar(upper))
    target = reward+args.gamma*(1-terminal)*clipped.mean(0)
    prediction = q_fn(obs, action)
    report = prediction_metrics(prediction, target)
    report.update({"critic_reward_units": critic_reward_units(args), "rows": len(obs), "target_mc_groups": samples, "next_policy_draws_per_group": group_draws,
                   "regenerated_target_mc_se": summary(cpu(args.gamma*(1-terminal)*clipped.std(0, unbiased=True)/math.sqrt(samples))),
                   "regenerated_target_clip_fraction": scalar((clipped != continuation).float().mean()),
                   "target_label": "Regenerated checkpoint expected-SARSA target with 32 MC groups, each using configured next_policy_samples draws before target clipping; not the exact historical fitting label or a ground-truth return."})
    return report


def small_replica_sensitivity(prediction, se, replicates, episodes):
    """Welch-style sensitivity to estimated continuation variance at small R."""
    from scipy.stats import t
    count = len(replicates)
    mean = replicates.mean(0)
    mc_variance = replicates.var(0, ddof=1)/count
    total_variance = se**2+mc_variance
    degrees = np.minimum(1e8, total_variance**2/np.maximum(mc_variance**2/max(1, count-1), 1e-30))
    valid = np.isfinite(prediction) & np.isfinite(se) & np.all(np.isfinite(replicates), axis=0)
    valid &= se >= 0
    groups = [np.flatnonzero(episodes == value) for value in np.unique(episodes)]
    rng = np.random.default_rng(1)
    draws = rng.integers(len(groups), size=(1000, len(groups)))
    totals = np.array([valid[index].sum() for index in groups])
    result = {"replicates": count, "approximate_effective_df": summary(degrees[valid]),
              "interpretation": "Welch-style t sensitivity treating head variance as known and continuation variance as estimated. It is not an exact pivot or proof of head calibration."}
    for level in (.6827, .9, .95):
        threshold = t.ppf((1+level)/2, degrees)*np.sqrt(total_variance)
        contained = valid & (np.abs(prediction-mean) <= threshold)
        hits = np.array([contained[index].sum() for index in groups])
        available = totals[draws].sum(-1)
        boot = hits[draws].sum(-1)/np.maximum(available, 1)
        result[str(level)] = {"estimate": float(contained.sum()/max(1, valid.sum())),
                              "source_episode_bootstrap_95": np.quantile(boot, [.025, .975]).tolist()}
    return result


def counterfactual_audit(agent, args, checkpoint, cli, covariance, refit_weights):
    from scripts.audit_q_contrast_legacy_mechanism import calibration_stats
    evidence = np.load(cli.counterfactuals, allow_pickle=False)
    metadata_path = cli.counterfactuals.with_name(cli.counterfactuals.stem.removesuffix("_arrays")+".json")
    if not metadata_path.exists():
        raise ValueError("Counterfactual metadata JSON is required to verify policy/checkpoint identity")
    metadata = json.loads(metadata_path.read_text())
    expected_hash = hashlib.sha256(cli.checkpoint.read_bytes()).hexdigest()
    if metadata.get("checkpoint_sha256") != expected_hash:
        raise ValueError("Counterfactual continuation policy came from a different checkpoint")
    module_hash = hashlib.sha256(Path(importlib.import_module(cli.module).__file__).read_bytes()).hexdigest()
    if metadata.get("module_sha256") != module_hash:
        raise ValueError("Counterfactual runner used a different model implementation/source hash")
    source_policy = metadata.get("protocol", {}).get("policy_source", "current")
    if source_policy != "behavior" or not checkpoint.get("prefit_matches_audit", False) or not (checkpoint.get("prefit") or {}).get("actor"):
        return {"available": False, "reason": "Matched post-critic calibration requires a saved behavior actor and physics --policy-source behavior. The checkpoint post-PPO actor is a different policy.",
                "observed_policy_source": source_policy}, {}
    observations = tensor(evidence["source_observations"])
    native = tensor(evidence["initial_native_actions"])
    states, candidates, dim = native.shape
    repeated = observations[:, None].expand(-1, candidates, -1).reshape(states*candidates, -1)
    physical = (2*native-1).reshape(states*candidates, dim)
    with torch.no_grad():
        feature, actual_q = batched_features(agent, repeated, physical)
        design = feature.transpose(0, 1).flatten(1).view(states, candidates, -1).double()/2
        weights = head_parameters(agent).flatten().double()
        predicted = actual_q.mean(-1).view(states, candidates).double()
        head_mathematical_prediction = design @ weights
        refit_predicted = design @ refit_weights.flatten()
        # Freeze SALE's action embedding at the center action, not at zero.
        zs = graph_compile(agent.fixed_encoder.zs)(observations)
        center_zsa = graph_compile(agent.fixed_encoder.zsa)(zs, 2*native[:, 0]-1)
        fixed_zs = zs[:, None].expand(-1, candidates, -1).reshape(states*candidates, -1)
        fixed_zsa = center_zsa[:, None].expand(-1, candidates, -1).reshape(states*candidates, -1)
        direct_hidden = graph_compile(agent.critic.features)(repeated, physical, fixed_zsa, fixed_zs)
        direct_predicted = torch.cat((graph_compile(agent.critic.q3)(direct_hidden[0]),
                                      graph_compile(agent.critic.q6)(direct_hidden[1])), -1).mean(-1).view(states, candidates).double()
        previous = copy.deepcopy(agent)
        previous.critic.load_state_dict(checkpoint["prefit"]["critic"])
        previous.fixed_encoder.load_state_dict(checkpoint["prefit"]["fixed_encoder"])
        _, previous_q = batched_features(previous, repeated, physical)
        previous_predicted = previous_q.mean(-1).view(states, candidates).double()
    minus, plus = evidence["query_minus_index"], evidence["query_plus_index"]
    hm, hp = evidence["query_minus_step"], evidence["query_plus_step"]
    valid = evidence["query_valid"].astype(bool)
    episodes = evidence["source_episode_ids"]
    requested_radius = evidence["query_requested_radius"]
    physical_returns = matched_physics_returns(evidence, args, metadata=metadata)
    result, arrays = {"checkpoint_identity_verified": True, "horizons": {}, "probes": int(valid.sum()),
                      "source_episode_clusters": len(np.unique(episodes)),
                      "scope": "Own-checkpoint policy counterfactuals from identical MuJoCo integration states; shared continuation quantiles across actions and independent replicate streams.",
                      "tail_note": "Finite-horizon returns are independent of Q but omit the remaining tail. Critic-bootstrapped returns are model-dependent sensitivity checks, not independent ground truth."}, {}
    result["critic_reward_units"] = critic_reward_units(args)
    result["tail_unit_handling"] = ("Raw independent returns; explicit raw critic-tail field preferred, otherwise verified legacy-engine rawR+(historical_bootstrappedR-normalizedR) recovery preserves the already discounted raw-Q tail without resimulation." if critic_reward_units(args) == "raw" else "Original normalized independent and normalized critic-bootstrapped bank arrays, unchanged.")
    result["fp32_runtime_vs_double_head_arithmetic_absolute_difference"] = summary(cpu((predicted-head_mathematical_prediction).abs()))
    result["prefit_comparison_scope"] = "Prefit and postfit critics see identical states/actions and the same current-behavior continuation bank. Prefit Q was trained under an earlier actor; its error combines optimization, representation and policy-lag effects. No nominal matched-policy prefit coverage is claimed."
    for name in ("contrast", "slope", "curvature"):
        predictions, standard_errors, raw_variances, direct_values, refit_values, previous_values = [], [], [], [], [], []
        measured = {key: [] for key in physical_returns}
        for probe in range(len(minus)):
            left, right = minus[probe], plus[probe]
            m, p = hm[:, probe], hp[:, probe]
            if name == "contrast":
                factors = np.stack((-np.ones(states), np.zeros(states), np.ones(states)), -1)
            elif name == "slope":
                factors = np.stack((-p/(m*(p+m)), (p-m)/(p*m), m/(p*(p+m))), -1)
            else:
                factors = np.stack((2/(m*(m+p)), -2/(m*p), 2/(p*(m+p))), -1)
            factors[~valid[:, probe]] = np.nan
            f = tensor(factors, dtype=torch.float64)
            index = [left, 0, right]
            direction = (design[:, index]*f.unsqueeze(-1)).sum(1)
            predictions.append(cpu((predicted[:, index]*f).sum(-1)))
            direct_values.append(cpu((direct_predicted[:, index]*f).sum(-1)))
            refit_values.append(cpu((refit_predicted[:, index]*f).sum(-1)))
            previous_values.append(cpu((previous_predicted[:, index]*f).sum(-1)))
            raw_variance = torch.einsum("bi,ij,bj->b", direction, covariance, direction)
            raw_variances.append(cpu(raw_variance))
            standard_errors.append(cpu(raw_variance.clamp_min(0).sqrt()))
            for source, returns in physical_returns.items():
                # returns[R,H,S,C]; all three action returns share continuation streams.
                measured[source].append((returns[..., index]*factors[None, None]).sum(-1))
        prediction, se = np.stack(predictions, -1), np.stack(standard_errors, -1)
        direct, refit = np.stack(direct_values, -1), np.stack(refit_values, -1)
        previous_value = np.stack(previous_values, -1)
        arrays[f"counterfactual_{name}_prediction"] = prediction
        arrays[f"counterfactual_{name}_head_se"] = se
        arrays[f"counterfactual_{name}_head_variance_raw"] = np.stack(raw_variances, -1)
        arrays[f"counterfactual_{name}_fixed_sale_prediction"] = direct
        arrays[f"counterfactual_{name}_refit_prediction"] = refit
        arrays[f"counterfactual_{name}_prefit_prediction"] = previous_value
        for source, source_measured in measured.items():
            values = np.stack(source_measured, -1)
            arrays[f"counterfactual_{source}_{name}"] = values
            for horizon_index, horizon in enumerate(evidence["horizons"]):
                row = result["horizons"].setdefault(str(horizon), {}).setdefault(source, {})
                target = values[:, horizon_index]
                row[name] = calibration_stats(prediction, se, target, episodes)
                row[name]["negative_projected_variance_count"] = int(np.sum(np.stack(raw_variances, -1) < 0))
                row[name]["small_replica_t_sensitivity"] = small_replica_sensitivity(prediction, se, target, episodes)
                target_mean = target.mean(0)
                row[name]["fixed_sale_at_center_rmse"] = float(np.sqrt(np.nanmean((direct-target_mean)**2)))
                row[name]["diagnostic_refit_head_rmse"] = float(np.sqrt(np.nanmean((refit-target_mean)**2)))
                row[name]["prefit_rmse_against_behavior_bank"] = float(np.sqrt(np.nanmean((previous_value-target_mean)**2)))
                row[name]["post_minus_prefit_rmse"] = row[name]["rmse"]-row[name]["prefit_rmse_against_behavior_bank"]
                row[name]["full_minus_fixed_sale_prediction_rmse"] = float(np.sqrt(np.nanmean((prediction-direct)**2)))
                row[name]["by_requested_radius"] = {}
                for radius in np.unique(requested_radius):
                    choose = requested_radius == radius
                    row[name]["by_requested_radius"][str(radius)] = calibration_stats(prediction[:, choose], se[:, choose], target[:, :, choose], episodes)
    result["units"] = "Slope and curvature are per unit of the recorded behavior-standard-deviation-scaled direction; asymmetric achieved action steps are used."
    heldout_fields = ("heldout_raw_observations", "heldout_raw_next", "heldout_native_actions", "heldout_raw_rewards", "heldout_terminations", "heldout_normalization_rows")
    if all(key in evidence for key in heldout_fields):
        behavior = behavior_policy_agent(agent, checkpoint)
        result["independent_fresh_td_evaluation"] = regenerated_td_evaluation(
            behavior, args, checkpoint, *[evidence[key] for key in heldout_fields])
    arrays["counterfactual_query_valid"] = valid
    arrays["counterfactual_source_episode_ids"] = episodes
    return result, arrays


def actor_objective(agent, observations, native, old_logprobs, advantages, args, entropy_only=False):
    alpha, beta = agent.policy(observations)
    distribution = Beta(alpha, beta, validate_args=False)
    logprob = (distribution.log_prob(native)-agent.log_action_scale).sum(-1)
    ratio = (logprob-old_logprobs).exp()
    entropy = (distribution.entropy()+agent.log_action_scale).sum(-1).mean()
    if entropy_only:
        return -entropy
    if args.norm_adv:
        advantages = (advantages-advantages.mean())/(advantages.std()+1e-8)
    loss = torch.maximum(-advantages*ratio, -advantages*ratio.clamp(1-args.clip_coef, 1+args.clip_coef)).mean()
    return loss-args.ent_coef*entropy


def actor_logprob_parameter_tangent(actor, observations, native, parameter_direction):
    """Exact first parameter tangent for this plain Linear/Tanh Beta actor."""
    value, tangent = observations, torch.zeros_like(observations)
    for name, layer in actor.named_children():
        if isinstance(layer, torch.nn.Linear):
            tangent = (F.linear(tangent, layer.weight)
                       + F.linear(value, parameter_direction[f"{name}.weight"], parameter_direction[f"{name}.bias"]))
            value = layer(value)
        elif isinstance(layer, torch.nn.Tanh):
            value = torch.tanh(value)
            tangent = (1-value.square())*tangent
        else:
            raise TypeError(f"No parameter tangent rule for actor layer {type(layer).__name__}")
    alpha, beta = (1+F.softplus(value)).chunk(2, -1)
    d_alpha, d_beta = (torch.sigmoid(value)*tangent).chunk(2, -1)
    total = alpha+beta
    return (d_alpha*(native.log()-torch.digamma(alpha)+torch.digamma(total))
            + d_beta*(torch.log1p(-native)-torch.digamma(beta)+torch.digamma(total))).sum(-1)


def normalized_score_projection(features, scores, weights, normalize, eps=1e-8):
    """Initial score-gradient projection and full head sensitivity, including std."""
    x = features-features.mean(0) if normalize else features
    linear = (x*scores[:, None]).mean(0)
    numerator = linear @ weights
    if not normalize:
        return numerator, linear, {"normalization_enabled": False}
    advantage = x @ weights
    std = advantage.std(unbiased=True)
    denominator = std+eps
    d_times_w = x.T @ advantage/(len(x)-1)
    sensitivity = linear/denominator-numerator*d_times_w/(std.clamp_min(1e-30)*denominator.square())
    expected_scale_derivative = numerator*eps/denominator.square()
    return numerator/denominator, sensitivity, {
        "normalization_enabled": True, "advantage_std": std,
        "head_global_scale_direction_derivative": sensitivity @ weights,
        "expected_eps_only_scale_direction_derivative": expected_scale_derivative,
        "normalization_note": "Differentiates both minibatch centering and std(A)+eps, not a frozen normalizer.",
    }


def actor_audit_source(args, checkpoint):
    """Select the recorded actor objective before touching score-surrogate labels."""
    mode = args.get("actor_mode", "q") if isinstance(args, dict) else getattr(args, "actor_mode", "q")
    update = checkpoint.get("actor_update", mode)
    if mode == "pathwise" or update == "pathwise" or checkpoint.get("score_actor_audit_supported") is False:
        return {"supported": False, "available": False, "actor_mode": mode, "actor_update": update,
                "reason": "Pathwise actor optimization is not a PPO score-surrogate update. Saved actor_advantages and likelihood ratios are diagnostic only; this utility skips score-based actor gradients/projections until a dedicated pathwise actor audit is implemented. Critic and latent audits remain available."}
    if update != mode:
        raise ValueError(f"Actor update metadata mismatch: args.actor_mode={mode}, actor_update={update}")
    if mode not in ("q", "gae"):
        return {"supported": False, "available": False, "actor_mode": mode,
                "reason": f"Unsupported actor update for score-surrogate audit: {mode}"}
    source = checkpoint.get("actor_Q_source", "prefit_value")
    if source not in ("postfit", "prefit_value"):
        raise ValueError(f"Unknown saved actor_Q_source: {source}")
    if source == "postfit":
        snapshot = checkpoint.get("actor_q_snapshot") or {}
        if not checkpoint.get("actor_q_snapshot_matches_audit", False) or not all(key in snapshot for key in ("critic", "fixed_encoder", "actor")):
            return {"supported": False, "available": False, "actor_mode": mode, "q_source": source,
                    "reason": "Postfit actor-Q source is declared, but its matched critic/fixed-encoder/behavior-actor snapshot is unavailable."}
        if not checkpoint.get("prefit_matches_audit", False) or not (checkpoint.get("prefit") or {}).get("actor"):
            return {"supported": False, "available": False, "actor_mode": mode, "q_source": source,
                    "reason": "Postfit Q-score audit requires the matched saved prefit rollout behavior actor; a post-update actor is not substituted."}
    return {"supported": True, "actor_mode": mode, "q_source": "postfit" if source == "postfit" else "prefit",
            "label_role": "actual Q score surrogate" if mode == "q" else "GAE score surrogate; Q projections are counterfactual"}


def actor_source_contracts():
    assert not actor_audit_source({"actor_mode": "pathwise"}, {})["supported"]
    assert not actor_audit_source({"actor_mode": "q"}, {"actor_update": "pathwise"})["supported"]
    assert actor_audit_source({"actor_mode": "q"}, {})["q_source"] == "prefit"
    postfit = {"actor_update": "q", "actor_Q_source": "postfit", "actor_q_snapshot_matches_audit": True,
               "actor_q_snapshot": {"critic": {}, "fixed_encoder": {}, "actor": {"contract": True}},
               "prefit_matches_audit": True, "prefit": {"actor": {"contract": True}}}
    assert actor_audit_source({"actor_mode": "q"}, postfit)["q_source"] == "postfit"
    assert actor_audit_source({"actor_mode": "gae"}, {"actor_Q_source": "prefit_value"})["q_source"] == "prefit"
    assert not actor_audit_source({"actor_mode": "q"}, {"actor_Q_source": "postfit"})["supported"]
    # Guard runs before audit_batch/actor_advantages are read at all.
    report, arrays = actor_audit(None, {"actor_mode": "pathwise"}, {}, 0, None)
    assert report["available"] is False and arrays == {}
    return ["pathwise/diagnostic-only actor skips PPO score analysis before label access", "legacy-prefit and matched-postfit Q-score snapshot selection, missing snapshot rejected"]


def actor_audit(agent, args, checkpoint, limit, covariance, precision=1.):
    selection = actor_audit_source(args, checkpoint)
    if not selection["supported"]:
        return selection, {}
    batch = checkpoint["audit_batch"]
    obs = flatten_rows(tensor(first(batch, "observations")))
    native = flatten_rows(tensor(first(batch, "native_actions")))
    old_lp = tensor(first(batch, "old_logprobs", "logprobs")).flatten()
    labels = tensor(first(batch, "actor_advantages", "advantages")).flatten()
    indices = torch.linspace(0, len(obs)-1, min(limit, len(obs)), device="cuda").long()
    obs, native, old_lp, labels = obs[indices], native[indices], old_lp[indices], labels[indices]
    prefit = checkpoint.get("prefit") or {}
    before = prefit.get("actor") if checkpoint.get("prefit_matches_audit", False) else None
    working = copy.deepcopy(agent)
    if before is not None:
        working.actor.load_state_dict(before)
    working.requires_grad_(False)
    working.actor.requires_grad_(True)
    parameters = tuple(working.actor.parameters())

    objective = graph_compile(lambda s, a, lp, y: actor_objective(working, s, a, lp, y, args))
    loss = objective(obs, native, old_lp, labels)
    gradients = torch.autograd.grad(loss, parameters)
    flat_gradient = torch.cat([x.flatten() for x in gradients])
    modules = parameter_metrics(working.actor, gradients)
    gradient_norm = flat_gradient.norm()
    result = {"actor_source_selection": selection, "rows": len(obs), "evaluation_weights": "behavior actor" if before is not None else "current checkpoint actor",
              "label": "Saved frozen actor advantages; selected deterministic subset, not a reconstructed historical minibatch.",
              "loss": scalar(loss), "preclip_gradient_norm": scalar(gradient_norm),
              "clip_multiplier": scalar((args.max_grad_norm/gradient_norm.clamp_min(1e-30)).clamp(max=1)),
              "parameters": modules}
    arrays = {"actor_initial_gradient": flat_gradient}
    if before is not None:
        movement = torch.cat([(now.detach()-before[name].to(now)).flatten() for name, now in agent.actor.named_parameters()])
        result["actual_whole_burst_movement_norm"] = scalar(movement.norm())
        result["actual_movement_vs_initial_negative_gradient_cosine"] = scalar(F.cosine_similarity(movement, -flat_gradient, dim=0))
        result["actual_movement_note"] = "Actual total PPO-burst parameter movement; initial-subset gradient is not the sequence of historical gradients."
        arrays["actor_actual_whole_burst_delta"] = movement

        # A directional projection avoids pretending the full actor parameter covariance is diagonal.
        names = [name for name, _ in working.actor.named_parameters()]
        start = {name: before[name].to("cuda") for name in names}
        tangent = {name: agent.actor.state_dict()[name].to("cuda")-start[name] for name in names}

        directional = graph_compile(lambda: actor_logprob_parameter_tangent(working.actor, obs, native, tangent))().detach()
        with torch.no_grad():
            actor_covariance = covariance
            if selection["q_source"] == "postfit":
                snapshot = checkpoint["actor_q_snapshot"]
                # The passed covariance is in the CURRENT postfit feature basis.
                # Refuse to combine it with a different saved actor-Q model.
                for module_name in ("critic", "fixed_encoder"):
                    for key, value in snapshot[module_name].items():
                        current = checkpoint["agent"].get(f"{module_name}.{key}")
                        if current is None or not torch.equal(value, current):
                            raise ValueError(f"Postfit actor-Q snapshot {module_name}.{key} differs from current covariance basis")
                    getattr(working, module_name).load_state_dict(snapshot[module_name])
                for key, value in snapshot["actor"].items():
                    if key not in before or not torch.equal(value, before[key]):
                        raise ValueError("Postfit actor-Q behavior actor differs from the saved prefit rollout actor")
                result["actual_update_covariance_snapshot"] = "Matched postfit actor_q_snapshot critic/fixed encoder with CURRENT postfit training history and supplied current-basis covariance; behavior actor remains saved prefit.actor."
                arrays["actor_postfit_head_covariance"] = actor_covariance
            else:
                if prefit.get("critic") is not None:
                    working.critic.load_state_dict(prefit["critic"])
                if prefit.get("fixed_encoder") is not None:
                    working.fixed_encoder.load_state_dict(prefit["fixed_encoder"])
                previous_history = prefit.get("training_history")
                if previous_history and prefit.get("history_valid", True):
                    proxy = {"training_history": previous_history}
                    old_data = dataset_from_checkpoint(proxy, 16384)
                    old_features, old_prediction = batched_features(working, old_data["observations"], old_data["actions"])
                    actor_covariance, old_report = huber_head_covariance(
                        old_features, old_prediction-old_data["targets"][:, None], old_data["clusters"], args.min_priority, precision)
                    old_report.pop("frozen_feature_newton_correction")
                    result["actual_update_covariance_snapshot"] = "Prefit critic/fixed encoder and previous fitting history, matching the critic used for actor labels."
                    result["prefit_head_covariance_metadata"] = old_report
                    arrays["actor_prefit_head_covariance"] = actor_covariance
                else:
                    result["actual_update_covariance_snapshot"] = "Current-basis fallback; no matching prefit fitting history. Mixed-basis uncertainty must not be interpreted as historical calibration."
            alpha, beta = graph_compile(working.policy)(obs)
            alternatives = Beta(alpha, beta, validate_args=False).sample((32,))
            s = obs[None].expand(32, -1, -1).reshape(-1, obs.shape[-1])
            feature_fn = graph_compile(lambda x, a: joint_features(working, x, a))
            phi_action = feature_fn(obs, 2*native-1).clone()
            phi_mean = feature_fn(s, (2*alternatives-1).reshape(-1, native.shape[-1])).view(32, len(obs), -1).mean(0)
            contrast_feature = (phi_action-phi_mean).double()/2
            direction_feature = (contrast_feature*directional.double()[:, None]).mean(0)
            head_weights = head_parameters(working).flatten().double()
            direction_mean = direction_feature @ head_weights
            direction_variance = direction_feature @ actor_covariance @ direction_feature
            direction_se = direction_variance.clamp_min(0).sqrt()
            result["actual_direction_raw_q_improvement"] = {
                "mean": scalar(direction_mean), "conditional_head_se": scalar(direction_se),
                "variance_raw": scalar(direction_variance),
                "scope": "Unnormalized return-objective projection along observed actor movement; NOT uncertainty in the normalized PPO gradient.",
            }
            normalized_value, sensitivity, normalization = normalized_score_projection(
                contrast_feature, directional.double(), head_weights, args.norm_adv)
            normalized_variance = sensitivity @ actor_covariance @ sensitivity
            result["normalized_initial_score_projection"] = {
                "mean": scalar(normalized_value),
                "conditional_head_se": scalar(normalized_variance.clamp_min(0).sqrt()),
                "variance_raw": scalar(normalized_variance), **normalization,
                "rank_one_global_scale_variance": scalar((sensitivity @ head_weights).square()),
                "scope": "Local normalized Q-score gradient component along the fixed observed actor direction, including head derivatives of centering/std. It is not a distribution over Adam-updated actor parameters.",
                "baseline_reconstruction_note": "Uses 32 NEW CUDA Beta baseline draws and this deterministic audit subset. Historical 8 baseline actions and actual PPO minibatch normalization were not recorded, so this is NOT the historical actor gradient.",
                "actor_label_mode": args.actor_mode,
            }
            result["projection_warning"] = "Conditional projections exclude representation uncertainty, integration MC error and nonlinear policy movement. They do not certify improvement. In a GAE actor arm, the Q-score projection is a counterfactual objective, not its actual label source."
            arrays["actor_actual_update_direction_feature"] = direction_feature
            arrays["actor_normalized_score_head_sensitivity"] = sensitivity

    # Optional fresh-return score reference: its labels use a bootstrapped baseline.
    returns = first(batch, "gae_returns", "returns", required=False)
    values = gae_reference_values(batch)
    if returns is not None and values is not None:
        gae = (tensor(returns).flatten()-tensor(values).flatten())[indices]
        other_loss = objective(obs, native, old_lp, gae)
        other = torch.cat([x.flatten() for x in torch.autograd.grad(other_loss, parameters)])
        result["q_vs_gae_initial_gradient_cosine"] = scalar(F.cosine_similarity(flat_gradient, other, dim=0))
        result["gae_gradient_norm"] = scalar(other.norm())
        result["gae_reference_note"] = "A noisy, bootstrapped fresh-return gradient reference, not the true policy gradient. Saved gae_values is preferred so the baseline and gae_returns share normalized GAE units even when Q is raw."
        arrays["actor_gae_reference_gradient"] = other
    return result, arrays


@torch.no_grad()
def prediction_metrics(prediction, target):
    residual = prediction-target[:, None]
    return {"mse_per_head": cpu(residual.square().mean(0)),
            "bias_per_head": cpu(residual.mean(0)),
            "mean_q_mse": scalar((prediction.mean(-1)-target).square().mean()),
            "twin_disagreement": summary(cpu((prediction[:, 0]-prediction[:, 1]).abs()))}


def plots(output, arrays):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    if "covariance_eigenvalues" in arrays:
        axes[0, 0].semilogy(np.sort(arrays["covariance_eigenvalues"])[::-1].clip(1e-30))
        axes[0, 0].set_title("Conditional head covariance spectrum")
    if "action_gradient" in arrays:
        x, y = np.abs(arrays["action_gradient"]).ravel(), arrays["action_gradient_se"].ravel()
        axes[0, 1].scatter(x, y, s=9, alpha=.4)
        axes[0, 1].set(xlabel="Absolute action slope", ylabel="Conditional head SE", title="Slope evidence")
        x, y = arrays["directional_curvature"].ravel(), arrays["directional_curvature_se"].ravel()
        axes[0, 2].errorbar(np.arange(len(x)), x, yerr=1.96*y, fmt=".", alpha=.35, linewidth=.5)
        axes[0, 2].axhline(0, color="black", linewidth=.7)
        axes[0, 2].set_title("Directional curvature ±1.96 conditional SE")
        axes[1, 0].scatter(arrays["direct_action_gradient"].ravel(), arrays["sale_action_gradient"].ravel(), s=9, alpha=.4)
        axes[1, 0].set(xlabel="Direct action path", ylabel="SALE action path", title="Action-gradient routes")
        axes[1, 1].scatter(arrays["action_gradient"].ravel(), arrays["finite_difference_gradient"].ravel(), s=9, alpha=.4)
        axes[1, 1].set(xlabel="Autodiff", ylabel="Finite difference", title="Slope numerical check")
    for name in ("encoder", "fixed_encoder", "fixed_encoder_target"):
        key = f"{name}_latent_eigenvalues"
        if key in arrays:
            axes[1, 2].semilogy(np.sort(arrays[key])[::-1].clip(1e-30), label=name)
    axes[1, 2].set_title("SALE latent covariance spectra")
    axes[1, 2].legend(fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=.15)
    fig.suptitle("SALE/Q mechanistic audit — uncertainty conditional on frozen features", fontsize=14)
    fig.tight_layout()
    fig.savefig(output/"sale_mechanisms.png", dpi=170)
    plt.close(fig)
    if "counterfactual_contrast_prediction" in arrays:
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        for column, name in enumerate(("contrast", "slope", "curvature")):
            source = "physics_raw_returns" if f"counterfactual_physics_raw_returns_{name}" in arrays else "physics_normalized_returns"
            target = arrays[f"counterfactual_{source}_{name}"][:, -1]
            measured = target.mean(0)
            mc_se = target.std(0, ddof=1)/math.sqrt(len(target))
            prediction = arrays[f"counterfactual_{name}_prediction"]
            se = arrays[f"counterfactual_{name}_head_se"]
            valid = np.isfinite(prediction) & np.isfinite(measured) & np.isfinite(se)
            axes[0, column].scatter(measured[valid], prediction[valid], s=9, alpha=.4)
            if valid.any():
                low = min(measured[valid].min(), prediction[valid].min())
                high = max(measured[valid].max(), prediction[valid].max())
                axes[0, column].plot([low, high], [low, high], color="black", linewidth=.7)
            axes[0, column].set(title=f"{name.title()}: independent finite-return effect", xlabel="MC return estimate", ylabel="Q prediction")
            color = mc_se/np.maximum(se, 1e-30)
            scatter = axes[1, column].scatter(se[valid], np.abs(prediction-measured)[valid],
                                             c=np.minimum(color[valid], 10), s=9, alpha=.5, cmap="viridis")
            axes[1, column].set(xlabel="Conditional head SE", ylabel="Absolute effect error")
            fig.colorbar(scatter, ax=axes[1, column], label="Continuation MC SE / head SE (capped at 10)")
        fig.suptitle("Own-behavior-policy counterfactual calibration — MC uncertainty remains separate")
        for ax in axes.flat:
            ax.grid(alpha=.15)
        fig.tight_layout()
        fig.savefig(output/"sale_counterfactual_calibration.png", dpi=170)
        plt.close(fig)


def json_default(value):
    if isinstance(value, torch.Tensor):
        return cpu(value).tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def clean_json(value):
    if isinstance(value, torch.Tensor):
        value = cpu(value)
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, dict):
        return {key: clean_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean_json(item) for item in value]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    return value


def mathematical_contracts(module_name):
    """Real algebra/compiled-derivative contracts; no training or benchmark claim."""
    unit_checks = unit_contracts()+gradient_rule_contracts()+actor_source_contracts()
    n = 128
    h = torch.zeros(2, n, 2, device="cuda")
    h[..., 0] = 1
    cluster = torch.arange(n, device="cuda")//8
    covariance, report = huber_head_covariance(h, torch.zeros(n, 2, device="cuda"), cluster, 1., 2.)
    torch.testing.assert_close(covariance[1, 1], torch.tensor(.5, device="cuda", dtype=torch.float64))
    torch.testing.assert_close(covariance[3, 3], torch.tensor(.5, device="cuda", dtype=torch.float64))
    torch.testing.assert_close(covariance[1, 3], torch.zeros((), device="cuda", dtype=torch.float64))
    error = ((cluster % 2).float()*2-1)[:, None].expand(-1, 2)*.5
    correlated, _ = huber_head_covariance(h, error, cluster, 1., 2.)
    assert correlated[0, 2] > 0
    assert .25*(correlated[0, 0]+correlated[2, 2]+2*correlated[0, 2]) > .25*(correlated[0, 0]+correlated[2, 2])
    assert torch.linalg.eigvalsh(correlated).min() >= -1e-12
    module = importlib.import_module(module_name)
    args = module.Args(hidden_dim=16, zs_dim=16)
    spaces = SimpleNamespace(single_action_space=gym.spaces.Box(-1., 1., (2,), np.float32),
                             single_observation_space=gym.spaces.Box(-np.inf, np.inf, (3,), np.float32))
    agent = module.Agent(spaces, args).cuda().requires_grad_(False)
    states = torch.randn(4, 3, device="cuda")
    actions = torch.rand(4, 2, device="cuda")-.5
    width = 2*(args.hidden_dim+1)
    report, arrays = derivative_audit(agent, states, actions, torch.eye(width, device="cuda", dtype=torch.float64), 4)
    assert report["routing_additivity_max_error"] < 1e-5
    assert np.max(np.abs(cpu(arrays["finite_difference_gradient"]-arrays["action_gradient"]))) < .002
    assert torch.isfinite(arrays["action_gradient_se"]).all()
    # CUDA autograd is an independent mathematical reference here only. The
    # actual audit path uses ordinary compiled tangent ops, not an AD fallback.
    reference_gradients, reference_hessians = [], []
    for index in range(len(states)):
        action = actions[index].clone().requires_grad_(True)
        value = agent.q_values(states[index:index+1], action[None]).mean()
        gradient = torch.autograd.grad(value, action, create_graph=True)[0]
        hessian = torch.stack([torch.autograd.grad(component, action, retain_graph=True)[0]
                               for component in gradient])
        reference_gradients.append(gradient.detach())
        reference_hessians.append(hessian.detach())
    torch.testing.assert_close(arrays["action_gradient"], torch.stack(reference_gradients), atol=2e-5, rtol=2e-4)
    torch.testing.assert_close(arrays["action_hessian"], torch.stack(reference_hessians), atol=5e-5, rtol=5e-4)
    feature = graph_compile(lambda s, a: joint_features(agent, s, a))(states, actions)
    manual_feature = graph_compile(lambda s, a, d: manual_feature_tangents(agent, s, a, d)[0])(states, actions, torch.ones_like(actions))
    torch.testing.assert_close(manual_feature, feature, atol=2e-6, rtol=2e-5)
    precision, _ = precision_audit(agent, states, actions, 4)
    assert precision["action_gradient_fp32_vs_fp64_absolute_error"]["max"] < 1e-4
    # Full derivative of actor advantage normalization must remove global
    # Q-scale uncertainty apart from the explicitly retained +eps effect.
    design = torch.randn(128, 11, device="cuda", dtype=torch.float64)
    scores = torch.randn(128, device="cuda", dtype=torch.float64)
    weights = torch.randn(11, device="cuda", dtype=torch.float64, requires_grad=True)
    objective, sensitivity, normalization = normalized_score_projection(design, scores, weights, True)
    unnormalized = design @ weights
    reference = (scores*(unnormalized-unnormalized.mean())).mean()/(unnormalized.std()+1e-8)
    reference_sensitivity = torch.autograd.grad(reference, weights)[0]
    torch.testing.assert_close(objective, reference, atol=1e-12, rtol=1e-11)
    torch.testing.assert_close(sensitivity, reference_sensitivity, atol=1e-12, rtol=1e-10)
    torch.testing.assert_close(normalization["head_global_scale_direction_derivative"],
                               normalization["expected_eps_only_scale_direction_derivative"], atol=1e-12, rtol=1e-8)
    scaled_objective, scaled_sensitivity, _ = normalized_score_projection(design, scores, 13*weights, True)
    torch.testing.assert_close(scaled_objective, objective, atol=1e-8, rtol=1e-7)
    torch.testing.assert_close(169*scaled_sensitivity.square().sum(), sensitivity.square().sum(), atol=1e-8, rtol=1e-7)
    assert (sensitivity @ weights).square() < 1e-12
    # First actor-parameter tangent is also compiled without forward AD.
    actor = copy.deepcopy(agent.actor).requires_grad_(True)
    native = torch.rand_like(actions)*.8+.1
    tangent = {name: torch.randn_like(parameter)*.1 for name, parameter in actor.named_parameters()}
    manual = graph_compile(lambda: actor_logprob_parameter_tangent(actor, states, native, tangent))()
    alpha, beta = (1+F.softplus(actor(states))).chunk(2, -1)
    logprob = Beta(alpha, beta).log_prob(native).sum(-1)
    references = []
    for row in range(len(states)):
        gradients = torch.autograd.grad(logprob[row], tuple(actor.parameters()), retain_graph=True)
        references.append(sum((gradient*tangent[name]).sum() for gradient, (name, _) in zip(gradients, actor.named_parameters())))
    torch.testing.assert_close(manual, torch.stack(references), atol=2e-5, rtol=2e-4)
    print(json.dumps({"contracts": "passed", "checks": ["nullspace prior retained with perfect fit", "independent prior cross-covariance zero", "shared-episode twin cross-covariance retained", "joint covariance PSD", "compiled manual feature Jacobian/Hessian vs CUDA autograd", "raw plus SALE action gradient additivity", "finite-difference slope", "CUDA FP32/FP64 derivative agreement", "complete centering/std head sensitivity vs autograd", "reward-unit/global-Q-scale invariance", "compiled actor-parameter tangent vs CUDA autograd"]+unit_checks,
                      "scope": "Mathematical contracts only; no shortened training run."}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--module", default="cleanrl.ppo_continuous_action_q_sale_v7")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"benchmarks/q_sale_v7/sale_audit")
    parser.add_argument("--counterfactuals", type=Path)
    parser.add_argument("--covariance-rows", type=int, default=16384)
    parser.add_argument("--derivative-states", type=int, default=64)
    parser.add_argument("--gradient-rows", type=int, default=1024)
    parser.add_argument("--precision", type=float, default=1.)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--contracts-only", action="store_true")
    cli = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; do not run this audit outside mlq")
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    torch.manual_seed(cli.seed)
    np.random.seed(cli.seed)
    if cli.contracts_only:
        mathematical_contracts(cli.module)
        return
    if cli.checkpoint is None:
        parser.error("--checkpoint is required unless --contracts-only")
    checkpoint = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
    module, args, agent = load_agent(checkpoint, cli.module)
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    data = dataset_from_checkpoint(checkpoint, cli.covariance_rows)
    if "targets" not in data:
        raise ValueError("An exact or explicitly regenerated TD target vector is needed for head uncertainty")
    features, prediction = batched_features(agent, data["observations"], data["actions"])
    residual = prediction-data["targets"][:, None]
    covariance, covariance_report = huber_head_covariance(
        features, residual, data["clusters"], args.min_priority, cli.precision)
    newton = covariance_report.pop("frozen_feature_newton_correction")
    parameter_se = covariance.diagonal().clamp_min(0).sqrt().view_as(newton)
    covariance_report["newton_correction_norm"] = scalar(newton.norm())
    covariance_report["newton_correction_relative_to_head_norm"] = scalar(newton.norm()/head_parameters(agent).norm().clamp_min(1e-30))
    covariance_report["newton_correction_to_parameter_se"] = summary(cpu(newton.abs()/parameter_se.clamp_min(1e-30)))
    refit_weights, refit_report = frozen_head_irls(features, data["targets"], head_parameters(agent),
                                                args.min_priority, cli.precision)
    spectrum = rank_summary(covariance)
    arrays = {"head_covariance": covariance, "covariance_eigenvalues": spectrum.pop("eigenvalues"),
              "covariance_raw_eigenvalues": spectrum.pop("raw_eigenvalues"),
              "fit_predictions": prediction, "fit_targets": data["targets"],
              "fit_residuals": residual, "fit_episode_clusters": data["clusters"],
              "fit_source_positions": data["positions"], "head_newton_correction": newton,
              "diagnostic_refit_head_weights": refit_weights}
    result = {
        "checkpoint": str(cli.checkpoint.resolve()),
        "checkpoint_sha256": hashlib.sha256(cli.checkpoint.read_bytes()).hexdigest(),
        "audit_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "module_sha256": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
        "training_implementation_sha256": checkpoint.get("implementation_sha256"),
        "training_implementation_identity_verified": checkpoint.get("implementation_sha256") is not None,
        "module": cli.module, "seed": cli.seed, "critic_reward_units": critic_reward_units(args),
        "checkpoint_reward_unit_metadata": checkpoint.get("reward_units"),
        "scope": "Frozen checkpoint analysis; no training or live model updates.",
        "counters": checkpoint.get("counters", {}), "target_bounds": checkpoint.get("target_bounds", {}),
        "head_uncertainty": {**covariance_report, **spectrum,
                             "data_source": data["source"], "source_rows_available": data["rows_available"],
                             "sampling_note": "Resampled histories use unit weights, since LAP sampling frequency is already present. No second probability weighting.",
                             "target_note": "Historical targets can mix frozen critic/encoder versions. This covariance is evaluated in the final checkpoint feature basis, not a claim that historical optimization used one stationary basis."},
        "fit_errors": prediction_metrics(prediction, data["targets"]),
        "diagnostic_frozen_head_refit": refit_report,
        "limitations": [
            "Conditional head covariance excludes feature/SALE uncertainty, bootstrap-model bias, and prior mean misspecification.",
            "M-estimator interpretation assumes near-stationary fitting and a fixed objective; score equilibrium and representation drift are reported to challenge those assumptions.",
            "Twin cross-covariance is included. Agreement between twins is not treated as calibrated epistemic uncertainty.",
            "Audit batch rows used for fitting are not independent held-out data.",
        ],
    }
    if checkpoint.get("implementation_sha256") is None:
        result["limitations"].append("This checkpoint lacks its training-startup implementation hash; the loaded model source cannot be verified against the historical training implementation.")
    derivative_report, derivative_arrays = derivative_audit(agent, data["observations"], data["actions"], covariance, cli.derivative_states)
    result["action_derivatives"] = derivative_report
    arrays.update(derivative_arrays)
    audit = checkpoint["audit_batch"]
    obs = flatten_rows(tensor(audit["observations"]))
    next_obs = flatten_rows(tensor(first(audit, "next_observations", "transition_observations")))
    native = flatten_rows(tensor(audit["native_actions"]))
    selection = torch.linspace(0, len(obs)-1, min(4096, len(obs)), device="cuda").long()
    latent_report, latent_arrays = latent_audit(agent, obs[selection], next_obs[selection], 2*native[selection]-1)
    result["sale_representation"] = latent_report
    arrays.update(latent_arrays)
    actor_report, actor_arrays = actor_audit(agent, args, checkpoint, cli.gradient_rows, covariance, cli.precision)
    result["actor_gradients"] = actor_report
    arrays.update(actor_arrays)
    behavior = behavior_policy_agent(agent, checkpoint)
    policy_agent = behavior if behavior is not None else agent
    beta_report, beta_arrays = beta_direction_uncertainty(policy_agent, data["observations"][:min(64, len(data["observations"]))], covariance)
    beta_report["policy_source"] = "saved behavior actor" if behavior is not None else "post-update actor; matching critic policy unavailable"
    result["beta_mean_concentration_gradients"] = beta_report
    arrays.update(beta_arrays)
    virtual_report, virtual_arrays = virtual_adam_audit(agent, args, checkpoint, data, cli.gradient_rows)
    result["cloned_one_step_adam_counterfactuals"] = virtual_report
    arrays.update(virtual_arrays)
    result["representation_swap"] = representation_jump_audit(
        agent, checkpoint, data["observations"][:1024], data["actions"][:1024])
    result["sampling_and_target_control"] = sampling_and_targets(checkpoint, args, data)
    result["huber_linear_fraction_per_head"] = cpu((residual.abs() >= args.min_priority).float().mean(0))
    raw_observations = first(audit, "raw_observations", required=False)
    if raw_observations is not None:
        result["uniform_current_rollout_regenerated_td_evaluation"] = regenerated_td_evaluation(
            policy_agent, args, checkpoint, cpu(flatten_rows(tensor(raw_observations))),
            cpu(flatten_rows(tensor(audit["raw_next"]))), cpu(native), cpu(audit["raw_rewards"]).reshape(-1),
            cpu(audit["terminations"]).reshape(-1), cpu(audit["env_ids"]).reshape(-1))
    if "sampling_probabilities" in data:
        probability = data["sampling_probabilities"]
        result["sampling_probability_at_draw"] = summary(cpu(probability))
    if cli.counterfactuals:
        counterfactual_report, counterfactual_arrays = counterfactual_audit(
            agent, args, checkpoint, cli, covariance, refit_weights)
        result["counterfactual_calibration"] = counterfactual_report
        arrays.update(counterfactual_arrays)
    else:
        result["counterfactual_calibration"] = {"available": False, "reason": "Provide own-policy --counterfactuals NPZ to assess return calibration. Neural derivative uncertainty alone does not establish calibration."}
    precision_report, precision_arrays = precision_audit(agent, data["observations"], data["actions"], cli.derivative_states)
    result["floating_point_resolution"] = precision_report
    arrays.update(precision_arrays)
    if "actor_advantages" in audit and "point_q" in audit:
        point = tensor(audit["point_q"]).flatten()
        ulp = torch.nextafter(point, torch.full_like(point, float("inf")))-point
        actor_rms = tensor(audit["actor_advantages"]).square().mean().sqrt()
        result["floating_point_resolution"]["historical_point_q_ulp_to_actor_advantage_rms"] = summary(cpu(ulp/actor_rms.clamp_min(1e-30)))
    converted = {name: cpu(value) for name, value in arrays.items()}
    np.savez_compressed(cli.output_dir/"sale_mechanisms.npz", **converted)
    result["nonfinite_reporting_note"] = "Nonfinite/undefined scalar diagnostics are exported as null; raw arrays preserve values for inspection."
    (cli.output_dir/"sale_mechanisms.json").write_text(json.dumps(clean_json(result), indent=2, allow_nan=False)+"\n")
    plots(cli.output_dir, converted)
    print(json.dumps({"output": str(cli.output_dir), "fit_rows": len(data["observations"]),
                      "derivative_states": derivative_report["states"],
                      "conditional_uncertainty": covariance_report["scope"]}, indent=2))


if __name__ == "__main__":
    main()
