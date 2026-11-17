"""Mechanistic audit of the completed Q-contrast CV checkpoint; run through mlq.

No training occurs. Physics branches restore complete MuJoCo integration state,
use shared continuation quantiles within a state, and independent continuation
replicates. Finite-horizon returns are independent evidence, not exact Q labels.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
from scipy.special import betaincinv
from scipy.stats import spearmanr, qmc
import torch
import torch.nn.functional as F
from torch.distributions import Beta

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cleanrl.shared.mujoco_env import make_mujoco_vector_env
from cleanrl.shared.ppo_loop import get_gae_fn
from cleanrl.shared.runtime import configure_runtime
from audit_sepclip_physics import integration_backend, integration_state, restore_states

MODULE = "cleanrl.ppo_continuous_action_q_contrast_analytic_kl_v2"
EPS = 1e-6


def summary(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return {"n": int(values.size), "finite": 0}
    return {"n": int(values.size), "finite": int(finite.size),
            "mean": float(finite.mean()), "std": float(finite.std()),
            "quantiles": {str(q): float(np.quantile(finite, q)) for q in (0, .05, .25, .5, .75, .95, 1)}}


def cosine(left, right):
    left, right = np.asarray(left), np.asarray(right)
    return float(np.sum(left*right)/(np.linalg.norm(left)*np.linalg.norm(right)+1e-30))


def array(tensor):
    return tensor.detach().cpu().numpy()


class Checkpoint:
    def __init__(self, path, module_name=MODULE, value_samples=32):
        self.module = importlib.import_module(module_name)
        self.snapshot = torch.load(path, map_location="cpu", weights_only=False)
        snap = self.snapshot
        self.args = self.module.Args(**snap["args"])
        normalizers = snap.get("normalizers", snap)
        if "obs_means" in normalizers:
            means, variances, reward_variances = (normalizers[key] for key in ("obs_means", "obs_variances", "reward_variances"))
        else:
            observation = next((normalizers[key] for key in ("observation", "obs", "obs_norm") if key in normalizers), None)
            reward = next((normalizers[key] for key in ("reward", "rew", "rew_norm") if key in normalizers), None)
            if observation is None or reward is None:
                raise ValueError(f"Checkpoint lacks recognized frozen normalizer fields: {list(normalizers)}")
            means, variances, reward_variances = observation["means"], observation["variances"], reward["variances"]
        self.means = np.asarray(means)
        self.scales = np.sqrt(np.asarray(variances)+1e-8)
        self.reward_scales = np.sqrt(np.asarray(reward_variances)+1e-8)
        low, high = (snap["agent"][name].numpy() for name in ("action_low", "action_high"))
        spaces = SimpleNamespace(
            single_action_space=gym.spaces.Box(low, high, dtype=np.float32),
            single_observation_space=gym.spaces.Box(-np.inf, np.inf, self.means.shape[1:], np.float64))
        self.agent = self.module.Agent(spaces, self.args).cuda().eval()
        self.agent.load_state_dict(snap["agent"])
        self.posterior = None
        if "posterior" in snap:
            self.posterior = self.module.ContrastPosterior(
                self.agent.critic, self.agent.action_dim, self.agent.pair_left,
                self.agent.pair_right, self.args.posterior_precision).cuda().eval()
            self.posterior.load_state_dict(snap["posterior"])
        self.agent.critic.requires_grad_(False)
        if self.posterior is not None:
            self.posterior.requires_grad_(False)
        # No CUDA-graph output donation: gradient comparisons use separate graphs.
        self.agent.actor.forward = torch.compile(self.agent.actor.forward, fullgraph=True, dynamic=False,
                                                options={"triton.cudagraphs": False})
        self.agent.critic.forward = torch.compile(self.agent.critic.forward, fullgraph=True, dynamic=False,
                                                 options={"triton.cudagraphs": False})
        if self.posterior is not None:
            self.posterior.model.forward = torch.compile(self.posterior.model.forward, fullgraph=True, dynamic=False,
                                                        options={"triton.cudagraphs": False})
            self._value = torch.compile(self._value_impl, fullgraph=True, dynamic=False,
                                        options={"triton.cudagraphs": False})
        else:
            self._q_value = torch.compile(self._q_value_impl, fullgraph=True, dynamic=False,
                                         options={"triton.cudagraphs": False})
        self.value_samples = value_samples
        # Fixed low-discrepancy nodes keep SALE tail estimates deterministic.
        self.value_uniforms = qmc.Sobol(self.agent.action_dim, scramble=True, seed=1).random_base2(int(np.log2(value_samples)))

    def normalize(self, raw, rows):
        return np.clip((raw-self.means[rows])/self.scales[rows], -10, 10).astype(np.float32)

    def _value_impl(self, observations):
        alpha, beta = self.agent.policy(observations)
        return (self.posterior.model(observations)*self.agent.moments(alpha, beta)).sum(-1)

    def _q_value_impl(self, observations, physical_actions):
        return self.agent.q_values(observations, physical_actions).mean(-1)

    @torch.no_grad()
    def policy(self, observations):
        logits = self.agent.actor(torch.as_tensor(observations, device="cuda"))
        parameters = F.softplus(logits)+1
        return np.split(array(parameters), 2, axis=-1)

    @torch.no_grad()
    def value(self, observations):
        if self.posterior is not None:
            return array(self._value(torch.as_tensor(observations, device="cuda")))
        # This tail sensitivity check is approximate for unrestricted SALE Q.
        # The independent finite-return evidence never uses these estimates.
        result = np.empty(len(observations))
        for start in range(0, len(observations), 1024):
            source = observations[start:start+1024]
            alpha, beta = self.policy(source)
            native = self.native(alpha[None], beta[None], self.value_uniforms[:, None, :])
            repeated = np.broadcast_to(source, (self.value_samples, *source.shape)).reshape(-1, source.shape[-1])
            predictions = self._q_value(torch.as_tensor(repeated.copy(), device="cuda"),
                                        torch.as_tensor((2*native-1).reshape(-1, self.agent.action_dim), device="cuda"))
            result[start:start+len(source)] = array(predictions).reshape(self.value_samples, -1).mean(0)
        return result

    def native(self, alpha, beta, uniforms):
        return np.clip(betaincinv(alpha, beta, uniforms), EPS, 1-EPS).astype(np.float32)


def collect(checkpoint, cli):
    """A full fresh evaluation batch plus exact simulator states for branching."""
    count = cli.episodes
    envs = make_mujoco_vector_env(checkpoint.args.env_id, count, num_threads=2)
    rows = np.arange(count) % len(checkpoint.means)
    raw, _ = envs.reset(seed=cli.seed)
    generator = np.random.default_rng(cli.seed)
    stored = {name: [] for name in ("observations", "next_observations", "native", "rewards", "terminations", "truncations",
                                  "raw_observations", "raw_next", "raw_rewards")}
    returns, states = np.zeros(count), []
    try:
        for step in range(1000):
            observations = checkpoint.normalize(raw, rows)
            if step in cli.capture_ages:
                for i in range(count):
                    if len(states) >= cli.states:
                        break
                    base = envs.envs[i].unwrapped
                    states.append({"state": integration_state(base), "episode_id": i,
                                   "rng": copy.deepcopy(base.np_random.bit_generator.state),
                                   "age": step, "row": int(rows[i]), "obs": raw[i].copy()})
            alpha, beta = checkpoint.policy(observations)
            native = checkpoint.native(alpha, beta, generator.uniform(EPS, 1-EPS, alpha.shape))
            stored["raw_observations"].append(raw.copy())
            next_raw, rewards, terms, truncs, infos = envs.step(2*native-1)
            transitions = checkpoint.module.raw_transition_observations(next_raw, terms, truncs, infos)
            stored["observations"].append(observations)
            stored["next_observations"].append(checkpoint.normalize(transitions, rows))
            stored["native"].append(native)
            stored["rewards"].append(np.clip(rewards/checkpoint.reward_scales[rows], -10, 10))
            stored["raw_next"].append(transitions.copy())
            stored["raw_rewards"].append(rewards.copy())
            stored["terminations"].append(np.asarray(terms, dtype=np.float32).copy())
            stored["truncations"].append(np.asarray(truncs, dtype=np.float32).copy())
            returns += rewards
            raw = next_raw
    finally:
        envs.close()
    if len(states) != cli.states:
        raise ValueError("episodes and capture ages do not supply requested state count")
    batch = {name: np.stack(values) for name, values in stored.items()}
    return batch, states, {"raw_episode_returns": returns.tolist(), "raw_return_summary": summary(returns),
                           "normalization": "checkpoint frozen rows", "normalization_rows": rows.tolist(),
                           "observation_clip_fraction": float(np.mean(np.abs(batch["observations"]) >= 10)),
                           "normalized_reward_clip_fraction": float(np.mean(np.abs(batch["rewards"]) >= 10)),
                           "policy_execution": "CUDA checkpoint actor, inverse-CDF Beta sampling"}


def joint_design(checkpoint, observations, native):
    with torch.no_grad():
        hidden = checkpoint.posterior.model.features(observations)
        hidden = torch.cat((hidden, torch.ones_like(hidden[:, :1])), -1)
        return (checkpoint.agent.basis(native).unsqueeze(-1)*hidden.unsqueeze(1)).flatten(1)


def posterior_geometry(checkpoint, batch, states):
    module, agent, posterior = checkpoint.module, checkpoint.agent, checkpoint.posterior
    observations = torch.as_tensor(batch["observations"].reshape(-1, checkpoint.means.shape[-1]), device="cuda")
    with torch.no_grad():
        alpha, beta = agent.policy(observations)
        coordinates = module.local_action_coordinates(alpha, beta)
        supported, local_mean, se = posterior.local_coefficients(observations, coordinates, checkpoint.args.confidence)
        behavior_mean = alpha/(alpha+beta)
        design_mean = joint_design(checkpoint, observations, behavior_mean)
        covariance = posterior.covariance.double()
        eig, vectors = torch.linalg.eigh(covariance)
        numerical_cutoff = eig[-1]*1e-10
        positive = eig[eig > numerical_cutoff]
        baseline_variance = torch.einsum("bi,ij,bj->b", design_mean.double(), covariance, design_mean.double())
        # Exact E_pi design uses action moments, not action at its mean.
        hidden = posterior.model.features(observations)
        hidden = torch.cat((hidden, torch.ones_like(hidden[:, :1])), -1)
        exact_mean_design = (agent.moments(alpha, beta).unsqueeze(-1)*hidden.unsqueeze(1)).flatten(1)
        exact_value_variance = torch.einsum("bi,ij,bj->b", exact_mean_design.double(), covariance, exact_mean_design.double())
        main_coefficients = agent.critic(observations)
        frozen_coefficients = posterior.model(observations)
        d, h = agent.action_dim, hidden.shape[-1]
        top = min(20, len(eig))
        local_np, se_np, supported_np = map(array, (local_mean, se, supported))
        per_degree = {}
        for label, section in (("slope", slice(0, d)), ("curvature", slice(d, 2*d)), ("interactions", slice(2*d, None))):
            z = np.abs(local_np[:, section]) / np.maximum(se_np[:, section], 1e-30)
            per_degree[label] = {"coefficient": summary(local_np[:, section]), "standard_error": summary(se_np[:, section]),
                                 "signal_to_standard_error": summary(z),
                                 "supported_fraction": float(np.mean(supported_np[:, section] != 0)),
                                 "sign_confident_95_fraction": float(np.mean(z > 1.96))}
        report = {
            "parameter_count": len(eig), "eigenvalues": array(eig).tolist(),
            "negative_eigenvalues": int((array(eig) < -float(eig[-1])*1e-7).sum()),
            "effective_rank_trace_squared": float(eig.sum().square()/eig.square().sum()),
            "condition_over_positive_spectrum": float(positive[-1]/positive[0]),
            "top_eigenvector_value_row_mass": array(vectors[:h, -top:].square().sum(0)).tolist(),
            "action_offset_block_trace_fraction": float(covariance[:h, :h].trace()/covariance.trace()),
            "variance_of_Q_at_policy_mean": summary(array(baseline_variance)),
            "variance_of_exact_policy_value": summary(array(exact_value_variance)),
            "expected_action_contrast_variance": summary(np.square(se_np).sum(-1)),
            "degrees": per_degree,
            "main_network_vs_actor_fit_coefficient_rmse": float((main_coefficients-frozen_coefficients).square().mean().sqrt()),
            "comparison_scope": "Main network was trained after the frozen actor fit. Its difference is representation/fit drift, not the exact saved neural prior displacement.",
            "missing_checkpoint_fields": ["linear fit design/information matrix", "episode score matrix", "pre-fit neural head", "optimizer states", "training rollout"],
            "calibration_scope": "Conditional linear-head uncertainty with fixed state features and TD labels; no certified neural or Bellman-target misspecification coverage.",
        }
    # Independent analytic derivatives of the polynomial readout.
    rows = np.array([s["row"] for s in states])
    selected = torch.as_tensor(checkpoint.normalize(np.stack([s["obs"] for s in states]), rows), device="cuda")
    with torch.no_grad():
        coeff = posterior.model(selected).double()
        alpha, beta = agent.policy(selected)
        physical = (2*alpha/(alpha+beta)-1).double()
    physical.requires_grad_()
    native = (physical+1)/2
    value = (module.action_basis(native, agent.pair_left, agent.pair_right)*coeff).sum(-1)
    gradient = torch.autograd.grad(value.sum(), physical, create_graph=True)[0]
    hessian = torch.stack([torch.autograd.grad(gradient[:, i].sum(), physical, retain_graph=True)[0] for i in range(d)], 1)
    expected_hessian = torch.diag_embed(3*coeff[:, 1+d:1+2*d])
    expected_hessian[:, agent.pair_left, agent.pair_right] = coeff[:, 1+2*d:]
    expected_hessian[:, agent.pair_right, agent.pair_left] = coeff[:, 1+2*d:]
    report["polynomial_hessian_autodiff_max_error"] = float((hessian-expected_hessian).abs().max())
    report["action_hessian_eigenvalues"] = array(torch.linalg.eigvalsh(hessian.detach())).tolist()
    return report, {"local_coefficient_mean": local_np, "local_coefficient_se": se_np,
                    "local_coefficient_supported": supported_np, "covariance_eigenvectors": array(vectors),
                    "state_action_gradients": array(gradient), "state_action_hessians": array(hessian)}


def gradient_analysis(checkpoint, batch):
    module, agent = checkpoint.module, checkpoint.agent
    time, episodes, obs_dim = batch["observations"].shape
    obs = torch.as_tensor(batch["observations"].reshape(-1, obs_dim), device="cuda")
    native = torch.as_tensor(batch["native"].reshape(-1, agent.action_dim), device="cuda")
    with torch.no_grad():
        old_logits = agent.actor(obs).clone()
        old_alpha, old_beta = (F.softplus(old_logits)+1).chunk(2, -1)
        old_logprob = Beta(old_alpha, old_beta, validate_args=False).log_prob(native).sum(-1)
        coordinates = module.local_action_coordinates(old_alpha, old_beta)
        supported, raw, _ = checkpoint.posterior.local_coefficients(obs, coordinates, checkpoint.args.confidence)
        samples = module.local_samples(native, coordinates, agent.pair_left, agent.pair_right)
        sampled_supported = (samples*supported).sum(-1)
        sampled_raw = (samples*raw).sum(-1)
        values = checkpoint._value(obs).clone().view(time, episodes)
        next_obs = torch.as_tensor(batch["next_observations"].reshape(-1, obs_dim), device="cuda")
        next_values = checkpoint._value(next_obs).clone().view(time, episodes)
        gae = get_gae_fn(compiled=True, explicit_next_values=True)
        advantages, _ = gae(torch.as_tensor(batch["rewards"], device="cuda", dtype=torch.float32), values,
                            torch.as_tensor(batch["terminations"], device="cuda"),
                            torch.as_tensor(batch["truncations"], device="cuda"), next_values,
                            checkpoint.args.gamma, checkpoint.args.gae_lambda)
        advantages = advantages.flatten().clone()
    logits = old_logits.detach().requires_grad_()
    alpha, beta = (F.softplus(logits)+1).chunk(2, -1)
    distribution = Beta(alpha, beta, validate_args=False)
    logprob = distribution.log_prob(native).sum(-1)
    ratio = (logprob-old_logprob).exp()
    moments = module.local_moments(alpha, beta, coordinates, agent.pair_left, agent.pair_right)
    def score_surrogate(labels):
        return torch.minimum(ratio*labels, ratio.clamp(1-checkpoint.args.clip_coef, 1+checkpoint.args.clip_coef)*labels).mean()
    components = {
        "fresh_gae_score": score_surrogate(advantages),
        "supported_q_integral": (moments*supported).sum(-1).mean(),
        "raw_q_integral": (moments*raw).sum(-1).mean(),
        "residual_score": score_surrogate(advantages-sampled_supported),
        "raw_residual_score": score_surrogate(advantages-sampled_raw),
        "kl_penalty": -checkpoint.args.q_kl_coef*module.beta_kl(old_alpha, old_beta, alpha, beta).sum(-1).mean(),
        "entropy_bonus": checkpoint.args.ent_coef*distribution.entropy().sum(-1).mean(),
    }
    components["actual_cv"] = components["residual_score"]+components["supported_q_integral"]+components["kl_penalty"]+components["entropy_bonus"]
    components["cv_without_confidence"] = components["raw_residual_score"]+components["raw_q_integral"]+components["kl_penalty"]+components["entropy_bonus"]
    parameters = tuple(agent.actor.parameters())
    names = [name for name, _ in agent.actor.named_parameters()]
    logit_gradients, flat, per_layer = {}, {}, {}
    for name, objective in components.items():
        g = torch.autograd.grad(objective, logits, retain_graph=True)[0].detach()
        logit_gradients[name] = g
        output = agent.actor(obs)
        derivatives = torch.autograd.grad(output, parameters, grad_outputs=g)
        flat[name] = np.concatenate([array(x).reshape(-1) for x in derivatives])
        per_layer[name] = {label: {"norm": float(np.linalg.norm(array(x))),
                                  "rms": float(np.sqrt(np.mean(array(x)**2)))} for label, x in zip(names, derivatives)}
    mean_seed = array(logit_gradients["fresh_gae_score"])
    with torch.no_grad():
        sigmoid_a, sigmoid_b = old_logits.sigmoid().chunk(2, -1)
        coordinate_grads = {}
        for name, grad in logit_gradients.items():
            ga, gb = grad.chunk(2, -1)
            ga, gb = ga/sigmoid_a, gb/sigmoid_b
            coordinate_grads[name] = {
                "mean_logit": array((old_alpha*old_beta/(old_alpha+old_beta))*(ga-gb)),
                "log_concentration": array(old_alpha*ga+old_beta*gb),
            }
    # Independent episode blocks are a variance proxy, not conditional-state oracle variance.
    block_names = ("fresh_gae_score", "actual_cv", "cv_without_confidence", "supported_q_integral", "raw_q_integral")
    episode_gradients = {name: [] for name in block_names}
    for episode in range(episodes):
        indices = torch.arange(time, device="cuda")*episodes+episode
        for name in block_names:
            output = agent.actor(obs[indices])
            grads = torch.autograd.grad(output, parameters, grad_outputs=logit_gradients[name][indices]*episodes)
            episode_gradients[name].append(np.concatenate([array(g).reshape(-1) for g in grads]))
    traces, block_arrays = {}, {}
    for name, gradients in episode_gradients.items():
        block_arrays[name] = np.stack(gradients)
        centered = block_arrays[name]-block_arrays[name].mean(0)
        traces[name] = float(np.square(centered).sum()/max(1, episodes-1))
    component_report = {}
    reference = flat["fresh_gae_score"]
    for name in components:
        component_report[name] = {
            "parameter_gradient_norm": float(np.linalg.norm(flat[name])),
            "cosine_with_fresh_gae": cosine(flat[name], reference),
            "projection_on_fresh_gae": float(flat[name]@reference/(reference@reference+1e-30)),
            "logit_gradient_norm": float(np.linalg.norm(array(logit_gradients[name]))),
            "mean_coordinate_norm": float(np.linalg.norm(coordinate_grads[name]["mean_logit"])),
            "concentration_coordinate_norm": float(np.linalg.norm(coordinate_grads[name]["log_concentration"])),
            "mean_coordinate_cosine_with_gae": cosine(coordinate_grads[name]["mean_logit"], coordinate_grads["fresh_gae_score"]["mean_logit"]),
            "concentration_coordinate_cosine_with_gae": cosine(coordinate_grads[name]["log_concentration"], coordinate_grads["fresh_gae_score"]["log_concentration"]),
            "layers": per_layer[name],
        }
    shifts = []
    with torch.no_grad():
        for direction in ("mean_separating", "concentration"):
            sign = torch.cat((torch.ones(agent.action_dim, device="cuda"),
                              torch.full((agent.action_dim,), -1. if direction == "mean_separating" else 1., device="cuda")))
            for amount in (-.2, -.05, .05, .2):
                a, b = (F.softplus(old_logits+amount*sign)+1).chunk(2, -1)
                new_dist = Beta(a, b, validate_args=False)
                new_ratio = (new_dist.log_prob(native).sum(-1)-old_logprob).exp()
                new_moments = module.local_moments(a, b, coordinates, agent.pair_left, agent.pair_right)
                raw_gain = (new_moments*raw).sum(-1).mean()
                supported_gain = (new_moments*supported).sum(-1).mean()
                kl = module.beta_kl(old_alpha, old_beta, a, b).sum(-1).mean()
                residual = advantages-sampled_supported
                residual_gain = torch.minimum(new_ratio*residual, new_ratio.clamp(.8, 1.2)*residual).mean()-residual.mean()
                shifts.append({"direction": direction, "logit_shift": amount,
                               "kl": float(kl), "kl_penalty": float(checkpoint.args.q_kl_coef*kl),
                               "raw_q_gain": float(raw_gain), "supported_q_gain": float(supported_gain),
                               "clipped_residual_gain": float(residual_gain),
                               "clip_fraction": float(((new_ratio-1).abs() > checkpoint.args.clip_coef).float().mean())})
    return {"scope": "First actor objective gradient on a fresh full-episode evaluation batch, fixed checkpoint Q; no stored optimizer or training batch exists.",
            "advantages": summary(array(advantages)), "sampled_q_supported": summary(array(sampled_supported)),
            "components": component_report,
            "actual_cv_global_clip_factor": min(1., checkpoint.args.max_grad_norm/(np.linalg.norm(flat["actual_cv"])+1e-6)),
            "q_residual_parameter_gradient_cosine": cosine(flat["supported_q_integral"], flat["residual_score"]),
            "gradient_cancellation_ratio": float(np.linalg.norm(flat["actual_cv"])/(sum(np.linalg.norm(flat[name]) for name in
                ("supported_q_integral", "residual_score", "kl_penalty", "entropy_bonus"))+1e-30)),
            "episode_gradient_covariance_trace": traces,
            "episode_variance_ratio_cv_to_gae": traces["actual_cv"]/(traces["fresh_gae_score"]+1e-30),
            "episode_variance_ratio_unshrunk_cv_to_gae": traces["cv_without_confidence"]/(traces["fresh_gae_score"]+1e-30),
            "controlled_output_shift_probes": shifts,
            "limitations": ["At the behavior policy the exact KL gradient is zero; later optimizer-step KL dynamics are not reconstructible without optimizer states.",
                            "Across-episode gradient covariance includes state occupancy and return variability; it is not a repeated-action, fixed-state variance estimate.",
                            "GAE here bootstraps this same checkpoint critic and is not independent evidence of correct Q derivatives; the physics branches provide that separate evidence.",
                            "Output shifts are diagnostic head-logit interventions, not fine-tuned policies or measured performance improvements."]}, {
                **{f"parameter_gradient_{name}": value for name, value in flat.items()},
                **{f"episode_gradients_{name}": value for name, value in block_arrays.items()},
                "fresh_advantages": array(advantages), "fresh_gae_logit_gradient": mean_seed,
            }


def action_candidates(checkpoint, states, cli):
    rows = np.array([s["row"] for s in states])
    obs = checkpoint.normalize(np.stack([s["obs"] for s in states]), rows)
    alpha, beta = checkpoint.policy(obs)
    mu = alpha/(alpha+beta)
    std = np.sqrt(alpha*beta/((alpha+beta)**2*(alpha+beta+1)))
    center = np.clip(mu, 10*EPS, 1-10*EPS)
    d = checkpoint.agent.action_dim
    directions = list(np.eye(d))
    if cli.random_directions:
        rng = np.random.default_rng(cli.seed+701)
        random = rng.normal(size=(cli.random_directions, d))
        directions.extend(random/np.linalg.norm(random, axis=-1, keepdims=True))
    directions = np.asarray(directions)
    candidates, probes = [center], []
    for direction_id, direction in enumerate(directions):
        tangent = std*direction
        plus_bound = np.min(np.where(tangent > 0, (1-EPS-center)/np.maximum(tangent, 1e-30),
                                     np.where(tangent < 0, (center-EPS)/np.maximum(-tangent, 1e-30), np.inf)), axis=-1)
        minus_bound = np.min(np.where(tangent > 0, (center-EPS)/np.maximum(tangent, 1e-30),
                                      np.where(tangent < 0, (1-EPS-center)/np.maximum(-tangent, 1e-30), np.inf)), axis=-1)
        for radius in cli.radii:
            plus, minus = np.minimum(radius, .999*plus_bound), np.minimum(radius, .999*minus_bound)
            minus_index = len(candidates)
            candidates.append(center-minus[:, None]*tangent)
            plus_index = len(candidates)
            candidates.append(center+plus[:, None]*tangent)
            probes.append({"direction_id": direction_id, "requested_radius": radius,
                           "minus": minus, "plus": plus,
                           "valid": np.minimum(plus, minus) >= cli.min_step,
                           "minus_index": minus_index, "plus_index": plus_index})
    return np.stack(candidates, 1).astype(np.float32), probes, directions, obs


def prediction_queries(checkpoint, states, candidates, probes, observations):
    s, count, d = candidates.shape
    obs = torch.as_tensor(np.repeat(observations, count, axis=0), device="cuda")
    actions = torch.as_tensor(candidates.reshape(-1, d), device="cuda")
    with torch.no_grad():
        design = joint_design(checkpoint, obs, actions).double().view(s, count, -1)
        coefficients = checkpoint.posterior.model(obs).double()
        basis = checkpoint.agent.basis(actions).double()
        values = (coefficients*basis).sum(-1).view(s, count)
        covariance = checkpoint.posterior.covariance.double()
        predictions = {name: [] for name in ("contrast_mean", "contrast_se", "contrast_variance_unclipped",
                                             "slope_mean", "slope_se", "slope_variance_unclipped",
                                             "curvature_mean", "curvature_se", "curvature_variance_unclipped")}
        for probe in probes:
            hp, hm = (np.where(probe["valid"], probe[name], np.nan) for name in ("plus", "minus"))
            indices = [probe["minus_index"], 0, probe["plus_index"]]
            weights = {
                "contrast": np.stack((-np.ones(s), np.zeros(s), np.ones(s)), -1),
                "slope": np.stack((-hp/(hm*(hp+hm)), (hp-hm)/(hp*hm), hm/(hp*(hp+hm))), -1),
                "curvature": np.stack((2/(hm*(hp+hm)), -2/(hp*hm), 2/(hp*(hp+hm))), -1),
            }
            for name, w in weights.items():
                weight = torch.as_tensor(w, device="cuda", dtype=torch.float64)
                direction = (design[:, indices]*weight.unsqueeze(-1)).sum(1)
                mean = (values[:, indices]*weight).sum(-1)
                variance = torch.einsum("bi,ij,bj->b", direction, covariance, direction)
                predictions[f"{name}_mean"].append(np.where(probe["valid"], array(mean), np.nan))
                predictions[f"{name}_se"].append(np.where(probe["valid"], array(variance.clamp_min(0).sqrt()), np.nan))
                predictions[f"{name}_variance_unclipped"].append(np.where(probe["valid"], array(variance), np.nan))
        return {name: np.stack(values, -1) for name, values in predictions.items()}


def physics_branches(checkpoint, states, candidates, cli):
    s, count, d = candidates.shape
    records = [record for record in states for _ in range(count)]
    rows = np.repeat([record["row"] for record in states], count)
    print(f"constructing {len(records)} exact-state fork environments", flush=True)
    envs = make_mujoco_vector_env(checkpoint.args.env_id, len(records), num_threads=2)
    envs.reset(seed=cli.seed)
    raw = restore_states(envs, records)
    state_error = max(float(np.max(np.abs(integration_state(e.unwrapped)-r["state"]))) for e, r in zip(envs.envs, records))
    observation_error = max(float(np.max(np.abs(raw[i]-r["obs"]))) for i, r in enumerate(records))
    if state_error != 0 or observation_error > 1e-10:
        raise RuntimeError(f"State restoration mismatch: state={state_error}, observation={observation_error}")
    zero = np.zeros((len(records), d), dtype=np.float32)
    first_obs, first_reward, *_ = envs.step(zero)
    first_obs, first_reward = first_obs.copy(), first_reward.copy()
    first_states = [integration_state(e.unwrapped) for e in envs.envs]
    restore_states(envs, records)
    repeat_obs, repeat_reward, *_ = envs.step(zero)
    replay_error = max(float(np.max(np.abs(first_obs-repeat_obs))), float(np.max(np.abs(first_reward-repeat_reward))),
                       max(float(np.max(np.abs(integration_state(e.unwrapped)-old))) for e, old in zip(envs.envs, first_states)))
    if replay_error != 0:
        raise RuntimeError(f"Full integration replay is not exact: {replay_error}")
    returns = np.empty((cli.replicates, len(cli.horizons), s, count))
    normalized_returns, bootstrapped = np.empty_like(returns), np.empty_like(returns)
    reward_clip_count = 0
    try:
        for replicate in range(cli.replicates):
            raw = restore_states(envs, records)
            observations = checkpoint.normalize(raw, rows)
            rng = np.random.default_rng(cli.seed+100003*replicate+1009)
            raw_total, normalized_total = np.zeros(len(records)), np.zeros(len(records))
            for step in range(max(cli.horizons)):
                if step == 0:
                    native = candidates.reshape(-1, d)
                else:
                    alpha, beta = checkpoint.policy(observations)
                    uniforms = np.repeat(rng.uniform(EPS, 1-EPS, (s, d)), count, axis=0)
                    native = checkpoint.native(alpha, beta, uniforms)
                raw, rewards, terms, truncs, _ = envs.step(2*native-1)
                if np.any(terms | truncs):
                    raise RuntimeError("Counterfactual crossed an episode boundary; shorten horizon or capture earlier")
                scaled = rewards/checkpoint.reward_scales[rows]
                reward_clip_count += int(np.count_nonzero(np.abs(scaled) > 10))
                raw_total += checkpoint.args.gamma**step*rewards
                normalized_total += checkpoint.args.gamma**step*np.clip(scaled, -10, 10)
                observations = checkpoint.normalize(raw, rows)
                if step+1 in cli.horizons:
                    index = cli.horizons.index(step+1)
                    returns[replicate, index] = raw_total.reshape(s, count)
                    normalized_returns[replicate, index] = normalized_total.reshape(s, count)
                    bootstrapped[replicate, index] = (normalized_total+checkpoint.args.gamma**(step+1)*checkpoint.value(observations)).reshape(s, count)
            print(f"counterfactual replicate {replicate+1}/{cli.replicates} complete", flush=True)
    finally:
        envs.close()
    return {"integration_backend": integration_backend(), "integration_restore_max_abs_error": state_error,
            "observation_restore_max_abs_error": observation_error, "paired_step_replay_max_abs_error": replay_error,
            "normalized_reward_clip_count": reward_clip_count,
            "replay_validation_transitions": 2*len(records),
            "environment_transitions": cli.replicates*max(cli.horizons)*len(records)}, {
                "physics_raw_returns": returns, "physics_normalized_returns": normalized_returns,
                "physics_critic_bootstrapped_returns": bootstrapped,
            }


def calibration_stats(prediction, posterior_se, measured_replicates, episode_ids=None):
    """Filter excluded probes and separate continuation MC from source-episode uncertainty."""
    measured_full = measured_replicates.mean(0)
    mc_full = measured_replicates.std(0, ddof=1)/np.sqrt(len(measured_replicates))
    valid = (np.isfinite(prediction) & np.isfinite(posterior_se) &
             np.all(np.isfinite(measured_replicates), axis=0) & (posterior_se >= 0))
    if episode_ids is None:
        episode_ids = np.arange(prediction.shape[0])
    episode_ids = np.asarray(episode_ids)
    if not np.any(valid):
        return {"total_queries": int(valid.size), "valid_queries": 0, "excluded_queries": int(valid.size)}
    predicted, se = prediction[valid], posterior_se[valid]
    measured, mc_se = measured_full[valid], mc_full[valid]
    error = predicted-measured
    total_se = np.sqrt(np.square(se)+np.square(mc_se))
    normalized = error/np.maximum(total_se, 1e-30)
    confident, measured_clear = np.abs(predicted) > 1.96*se, np.abs(measured) > 1.96*mc_se
    wrong_sign = predicted*measured < 0

    def rank_correlation(left, right):
        return float(spearmanr(left, right).statistic) if np.std(left) > 0 and np.std(right) > 0 else None

    correlation = rank_correlation(se, np.abs(error))
    quantiles = np.quantile(se, np.linspace(0, 1, 5))
    bins = []
    for index in range(4):
        mask = ((se >= quantiles[index]) & (se <= quantiles[index+1] if index == 3 else se < quantiles[index+1]))
        if np.any(mask):
            bins.append({"n": int(mask.sum()), "mean_se": float(se[mask].mean()),
                         "rmse": float(np.sqrt(np.square(error[mask]).mean())), "mean_mc_se": float(mc_se[mask].mean())})
    # Entire episodes are sampled as clusters. Two saved states in one episode
    # are never treated as two independent source trajectories.
    unique = np.unique(episode_ids[np.any(valid, axis=1)])
    groups = [np.flatnonzero(episode_ids == episode) for episode in unique]
    cluster_counts = np.array([valid[rows].sum() for rows in groups])
    z_full = (prediction-measured_full)/np.maximum(np.sqrt(np.square(posterior_se)+np.square(mc_full)), 1e-30)
    coverage_ci = {}
    rng = np.random.default_rng(1)
    draws = rng.integers(len(groups), size=(1000, len(groups)))
    for level, z in ((.6827, 1), (.9, 1.644854), (.95, 1.959964)):
        counts = np.array([np.sum(valid[rows] & (np.abs(z_full[rows]) <= z)) for rows in groups])
        boot = counts[draws].sum(-1)/cluster_counts[draws].sum(-1)
        coverage_ci[str(level)] = {"estimate": float(np.mean(np.abs(normalized) <= z)),
                                   "source_episode_bootstrap_95": np.quantile(boot, [.025, .975]).tolist()}
    rank_boot = []
    for draw in draws[:300]:
        rows = np.concatenate([groups[index] for index in draw])
        mask = valid[rows]
        value = rank_correlation(posterior_se[rows][mask], np.abs(prediction[rows][mask]-measured_full[rows][mask]))
        if value is not None:
            rank_boot.append(value)
    return {"total_queries": int(valid.size), "valid_queries": int(valid.sum()), "excluded_queries": int((~valid).sum()),
            "source_episode_clusters": int(len(unique)), "prediction": summary(predicted), "measured_mean": summary(measured),
            "posterior_se": summary(se), "continuation_mean_mc_se": summary(mc_se),
            "rmse": float(np.sqrt(np.square(error).mean())), "signed_bias": float(error.mean()),
            "error_mse_minus_continuation_mc_variance": float(np.mean(np.square(error)-np.square(mc_se))),
            "mean_predicted_variance": float(np.square(se).mean()),
            "correlation": float(np.corrcoef(predicted, measured)[0, 1]) if np.std(predicted) > 0 and np.std(measured) > 0 else None,
            "se_absolute_error_spearman": correlation,
            "se_absolute_error_spearman_episode_bootstrap_95": np.quantile(rank_boot, [.025, .975]).tolist() if rank_boot else None,
            "noise_adjusted_standardized_error": summary(normalized), "noise_adjusted_coverage": coverage_ci,
            "posterior_interval_contains_mc_point": {str(level): float(np.mean(np.abs(error) <= z*se)) for level, z in ((.6827, 1), (.9, 1.644854), (.95, 1.959964))},
            "posterior_sign_confident_fraction": float(confident.mean()),
            "sign_error_when_both_signs_clear": float(wrong_sign[confident & measured_clear].mean()) if np.any(confident & measured_clear) else None,
            "confident_wrong_fraction_of_all": float(np.mean(confident & measured_clear & wrong_sign)),
            "se_to_measured_effect_rms": float(np.sqrt(np.square(se).mean())/(np.sqrt(np.square(measured).mean())+1e-30)),
            "uncertainty_quartiles": bins}


def calibration_report(predictions, physics, probes, cli, episode_ids):
    report, arrays = {}, {}
    for horizon_id, horizon in enumerate(cli.horizons):
        row = {"tail_discount": cli.gamma**horizon}
        for source in ("physics_normalized_returns", "physics_critic_bootstrapped_returns"):
            values = physics[source][:, horizon_id]
            measured = {name: [] for name in ("contrast", "slope", "curvature")}
            for probe in probes:
                hp, hm = (np.where(probe["valid"], probe[name], np.nan) for name in ("plus", "minus"))
                minus, center, plus = values[:, :, probe["minus_index"]], values[:, :, 0], values[:, :, probe["plus_index"]]
                measured["contrast"].append(np.where(probe["valid"], plus-minus, np.nan))
                measured["slope"].append((hm/(hp*(hp+hm)))*(plus-center)+(hp/(hm*(hp+hm)))*(center-minus))
                measured["curvature"].append(2*((plus-center)/hp-(center-minus)/hm)/(hp+hm))
            row[source] = {}
            for name, queries in measured.items():
                target = np.stack(queries, -1)
                arrays[f"{source}_h{horizon}_{name}"] = target
                row[source][name] = calibration_stats(predictions[f"{name}_mean"], predictions[f"{name}_se"], target, episode_ids)
                row[source][name]["negative_predicted_variance_count"] = int(np.sum(predictions[f"{name}_variance_unclipped"] < 0))
                row[source][name]["by_requested_radius"] = {}
                for radius in cli.radii:
                    select = np.array([probe["requested_radius"] == radius for probe in probes])
                    row[source][name]["by_requested_radius"][str(radius)] = calibration_stats(
                        predictions[f"{name}_mean"][:, select], predictions[f"{name}_se"][:, select], target[:, :, select], episode_ids)
        report[str(horizon)] = row
    return report, arrays


def figures(out_dir, report, predictions, calibration, prefix="legacy"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    horizon = max(map(int, report["physics_calibration"]))
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for column, name in enumerate(("contrast", "slope", "curvature")):
        measured = calibration[f"physics_normalized_returns_h{horizon}_{name}"].mean(0)
        error = predictions[f"{name}_mean"]-measured
        se = predictions[f"{name}_se"]
        axes[0, column].scatter(measured.reshape(-1), predictions[f"{name}_mean"].reshape(-1), s=7, alpha=.4)
        limits = [min(np.nanmin(measured), np.nanmin(predictions[f"{name}_mean"])),
                  max(np.nanmax(measured), np.nanmax(predictions[f"{name}_mean"]))]
        axes[0, column].plot(limits, limits, color="black", linewidth=.7)
        axes[0, column].set(title=f"{name.title()}: prediction vs H={horizon}", xlabel="Measured finite-return effect", ylabel="Posterior mean")
        axes[1, column].scatter(se.reshape(-1), np.abs(error).reshape(-1), s=7, alpha=.4)
        axes[1, column].set(xlabel="Predicted standard error", ylabel="Absolute finite-return error")
        axes[1, column].plot([0, np.nanmax(se)], [0, np.nanmax(se)], color="black", linewidth=.7)
    fig.suptitle("Legacy Q uncertainty: interval coverage and sharpness require separate tests")
    fig.tight_layout()
    fig.savefig(out_dir/f"{prefix}_calibration.png", dpi=150)
    plt.close(fig)
    gradient = report["gradient_analysis"]["components"]
    names = ["fresh_gae_score", "supported_q_integral", "raw_q_integral", "residual_score", "actual_cv", "cv_without_confidence"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(np.arange(len(names)), [gradient[n]["parameter_gradient_norm"] for n in names])
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Actor parameter gradient norm")
    axes[1].bar(np.arange(len(names)), [gradient[n]["cosine_with_fresh_gae"] for n in names])
    axes[1].set_ylabel("Cosine with fresh GAE gradient")
    for ax in axes:
        ax.set_xticks(np.arange(len(names)), names, rotation=35, ha="right")
        ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(out_dir/f"{prefix}_gradient_components.png", dpi=150)
    plt.close(fig)


def validate_contracts():
    """Analytic polynomial and missing-probe contracts before expensive physics."""
    hp = np.array([.2, .7, 1.9])
    hm = np.array([.8, .3, .4])
    linear, curvature, offset = np.array([.7, -2., .3]), np.array([-3., .4, 2.]), 19.
    plus = offset+hp*linear+.5*hp**2*curvature
    minus = offset-hm*linear+.5*hm**2*curvature
    first = hm/(hp*(hp+hm))*(plus-offset)+hp/(hm*(hp+hm))*(offset-minus)
    second = 2*((plus-offset)/hp-(offset-minus)/hm)/(hp+hm)
    np.testing.assert_allclose(first, linear, atol=1e-12)
    np.testing.assert_allclose(second, curvature, atol=1e-12)
    mean = np.arange(16.).reshape(4, 4)
    prediction, se = mean.copy(), np.ones_like(mean)
    prediction[0, 0] = np.nan
    result = calibration_stats(prediction, se, np.repeat(mean[None], 8, axis=0), np.array([0, 0, 1, 1]))
    if (result["valid_queries"] != 15 or result["excluded_queries"] != 1 or result["source_episode_clusters"] != 2
            or result["noise_adjusted_coverage"]["0.95"]["estimate"] != 1):
        raise AssertionError("Finite-query/episode-cluster calibration contract failed")


def main():
    start = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/HalfCheetah-v4__q_contrast_v2_fresh_cv__1__1794623284/checkpoint.pt")
    parser.add_argument("--out-dir", type=Path, default=Path("benchmarks/q_sale_v7"))
    parser.add_argument("--module", default=MODULE)
    parser.add_argument("--prefix", default="legacy")
    parser.add_argument("--physics-only", action="store_true")
    parser.add_argument("--value-samples", type=int, default=32,
                        help="fixed Sobol sample count for a SALE critic tail check; legacy moments are exact")
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--states", type=int, default=32)
    parser.add_argument("--capture-ages", type=int, nargs="+", default=[125, 250])
    parser.add_argument("--horizons", type=int, nargs="+", default=[32, 128, 512])
    parser.add_argument("--radii", type=float, nargs="+", default=[.5, 1., 2.])
    parser.add_argument("--random-directions", type=int, default=0)
    parser.add_argument("--min-step", type=float, default=1e-4,
                        help="exclude derivatives when either achieved standardized action step is smaller")
    parser.add_argument("--replicates", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1)
    cli = parser.parse_args()
    if cli.episodes < 2 or cli.states < 2 or cli.states > cli.episodes*len(cli.capture_ages):
        parser.error("Need episodes/states >=2 and enough capture ages to supply states")
    if cli.replicates < 2 or min(cli.radii) <= 0 or min(cli.horizons) < 1 or max(cli.capture_ages)+max(cli.horizons) >= 1000:
        parser.error("Need independent continuation replicates, positive radii/horizons, no fork time-limit crossing")
    if cli.min_step <= 0 or cli.value_samples < 2 or cli.value_samples & (cli.value_samples-1):
        parser.error("Need positive min-step and a power-of-two value sample count")
    if not cli.prefix or "/" in cli.prefix or "\\" in cli.prefix:
        parser.error("prefix must be a filename label")
    validate_contracts()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; queue this audit with mlq")
    torch.manual_seed(cli.seed)
    torch._dynamo.config.recompile_limit = 64
    checkpoint = Checkpoint(cli.checkpoint, cli.module, cli.value_samples)
    if checkpoint.posterior is None and not cli.physics_only:
        parser.error("The unrestricted SALE adapter requires --physics-only; use its separate gradient/uncertainty audit")
    if checkpoint.args.env_id != "HalfCheetah-v4":
        parser.error("This full-episode fork protocol is specified for HalfCheetah-v4")
    cli.gamma = checkpoint.args.gamma
    cli.out_dir.mkdir(parents=True, exist_ok=True)
    batch, states, evaluation = collect(checkpoint, cli)
    timings = {"load_and_collection_seconds": time.perf_counter()-start}
    print("fresh full-episode evaluation batch collected", flush=True)
    phase = time.perf_counter()
    if cli.physics_only:
        geometry, geometry_arrays, gradients, gradient_arrays = {"omitted": True}, {}, {"omitted": True}, {}
    else:
        geometry, geometry_arrays = posterior_geometry(checkpoint, batch, states)
        gradients, gradient_arrays = gradient_analysis(checkpoint, batch)
    timings["geometry_and_gradients_seconds"] = time.perf_counter()-phase
    print("posterior geometry and gradient decomposition complete", flush=True)
    candidates, probes, directions, observations = action_candidates(checkpoint, states, cli)
    predictions = prediction_queries(checkpoint, states, candidates, probes, observations) if checkpoint.posterior is not None else {}
    phase = time.perf_counter()
    physics, physics_arrays = physics_branches(checkpoint, states, candidates, cli)
    timings["physics_seconds"] = time.perf_counter()-phase
    phase = time.perf_counter()
    episode_ids = np.array([s["episode_id"] for s in states])
    calibration, calibration_arrays = calibration_report(predictions, physics_arrays, probes, cli, episode_ids) if predictions else ({}, {})
    timings["calibration_summary_seconds"] = time.perf_counter()-phase
    timings["runner_wall_seconds_before_export"] = time.perf_counter()-start
    source_rows = np.array([s["row"] for s in states])
    source_alpha, source_beta = checkpoint.policy(observations)
    source_std = np.sqrt(source_alpha*source_beta/((source_alpha+source_beta)**2*(source_alpha+source_beta+1)))
    t, e = batch["rewards"].shape
    heldout_arrays = {
        "heldout_shape": np.array([t, e]),
        "heldout_raw_observations": batch["raw_observations"].reshape(t*e, -1),
        "heldout_raw_next": batch["raw_next"].reshape(t*e, -1),
        "heldout_observations": batch["observations"].reshape(t*e, -1),
        "heldout_native_actions": batch["native"].reshape(t*e, -1),
        "heldout_raw_rewards": batch["raw_rewards"].reshape(-1),
        "heldout_terminations": batch["terminations"].reshape(-1),
        "heldout_truncations": batch["truncations"].reshape(-1),
        "heldout_normalization_rows": np.tile(np.arange(e) % len(checkpoint.means), t),
        "heldout_episode_ids": np.tile(np.arange(e), t),
        "heldout_time_indices": np.repeat(np.arange(t), e),
    }
    probe_arrays = {
        "source_raw_observations": np.stack([s["obs"] for s in states]),
        "source_observations": observations, "source_episode_ids": episode_ids,
        "source_capture_ages": np.array([s["age"] for s in states]),
        "source_integration_states": np.stack([s["state"] for s in states]),
        "normalization_rows": source_rows, "source_policy_alpha": source_alpha,
        "source_policy_beta": source_beta, "source_native_centers": candidates[:, 0],
        "source_observation_means": checkpoint.means[source_rows],
        "source_observation_scales": checkpoint.scales[source_rows],
        "source_reward_scales": checkpoint.reward_scales[source_rows],
        "initial_native_actions": candidates, "directions": directions,
        "physical_directions": 2*source_std[:, None, :]*directions[None],
        "query_minus_index": np.array([p["minus_index"] for p in probes]),
        "query_plus_index": np.array([p["plus_index"] for p in probes]),
        "query_direction_id": np.array([p["direction_id"] for p in probes]),
        "query_requested_radius": np.array([p["requested_radius"] for p in probes]),
        "query_minus_step": np.stack([p["minus"] for p in probes], -1),
        "query_plus_step": np.stack([p["plus"] for p in probes], -1),
        "query_valid": np.stack([p["valid"] for p in probes], -1),
        "horizons": np.array(cli.horizons), "gamma": np.array(cli.gamma),
        "continuation_seeds": np.array([cli.seed+100003*r+1009 for r in range(cli.replicates)]),
    }
    report = {
        "checkpoint": str(Path(cli.checkpoint).resolve()),
        "checkpoint_sha256": hashlib.sha256(Path(cli.checkpoint).read_bytes()).hexdigest(),
        "audit_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "module_sha256": hashlib.sha256(Path(checkpoint.module.__file__).read_bytes()).hexdigest(),
        "protocol": {k: str(v) if isinstance(v, Path) else v for k, v in vars(cli).items()},
        "checkpoint_args": vars(checkpoint.args), "evaluation": evaluation,
        "posterior_geometry": geometry, "gradient_analysis": gradients,
        "physics_protocol": physics, "physics_calibration": calibration,
        "states": [{"age": s["age"], "episode_id": s["episode_id"], "normalization_row": s["row"],
                    "raw_observation": s["obs"].tolist(), "environment_rng_state": s["rng"]} for s in states],
        "timings": timings, "source_episode_count": len(np.unique(episode_ids)),
        "total_integration_transitions": cli.episodes*1000+physics["replay_validation_transitions"]+physics["environment_transitions"],
        "valid_derivative_queries": int(probe_arrays["query_valid"].sum()),
        "excluded_small_step_queries": int((~probe_arrays["query_valid"]).sum()),
        "tail_value_integration": {"method": "exact polynomial Beta moments" if checkpoint.posterior is not None else "fixed scrambled Sobol inverse-Beta samples",
                                   "samples": None if checkpoint.posterior is not None else cli.value_samples},
        "queries": [{key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in p.items()} for p in probes],
        "limitations": ["Finite-horizon effects omit continuation value; convergence across horizons and gamma^H quantify, but do not certify, the omitted-tail bias.",
                        "Critic-bootstrapped effects share the model being audited and are sensitivity checks, not independent truth.",
                        "Source uncertainty intervals cluster by source episode, not by saved state or query. Independent continuation-replicate MC errors are reported separately.",
                        "Stored neural prior, optimizer states and training data were not saved. Historical gradient dynamics and exact prior-fit displacement cannot be reconstructed.",
                        "Frozen-normalization checkpoint evaluation need not match the training occupancy with updating normalization."],
    }
    (cli.out_dir/f"{cli.prefix}_mechanism.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    np.savez_compressed(cli.out_dir/f"{cli.prefix}_mechanism_arrays.npz", **geometry_arrays, **gradient_arrays,
                        **physics_arrays, **calibration_arrays, **predictions, **probe_arrays, **heldout_arrays)
    if not cli.physics_only:
        figures(cli.out_dir, report, predictions, calibration_arrays, cli.prefix)
    print(json.dumps({"out_dir": str(cli.out_dir), "return": evaluation["raw_return_summary"],
                      "wall_seconds": time.perf_counter()-start,
                      "gradient_variance_ratio": gradients.get("episode_variance_ratio_cv_to_gae"),
                      "long_horizon_contrast": calibration.get(str(max(cli.horizons)), {}).get("physics_normalized_returns", {}).get("contrast", {})}), flush=True)


if __name__ == "__main__":
    main()
