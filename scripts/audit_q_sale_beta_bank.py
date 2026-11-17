"""Matched-policy Beta score audit from an independent crossed action/physics bank.

Queue CUDA execution through mlq. Score identities are exact; their finite-bank
integrals and conditional frozen-head intervals are estimates, not exact truth.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cleanrl.shared.runtime import configure_runtime
from cleanrl.shared.rollout_graph import graph_compile


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def encode(value):
    if isinstance(value, torch.Tensor):
        return encode(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return encode(value.tolist())
    if isinstance(value, np.generic):
        return encode(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode(v) for v in value]
    return value


def summary(value):
    x = np.asarray(value, float).ravel()
    x = x[np.isfinite(x)]
    return ({"n": int(len(x)), "mean": x.mean(), "median": np.median(x),
             "min": x.min(), "max": x.max(), "rms": np.sqrt(np.mean(x*x))} if len(x) else {"n": 0})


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


def critic_conversion_factor(args, comparison, scales):
    units = critic_reward_units(args)
    if comparison == "raw":
        return np.ones_like(scales) if units == "raw" else scales
    if comparison == "normalized":
        return 1/scales if units == "raw" else np.ones_like(scales)
    if comparison == "critic_bootstrapped":
        return np.ones_like(scales)
    raise ValueError(f"Unknown comparison units: {comparison}")


def pressure_array_pack(kind, gradient, variance, jacobian=None):
    """Disjoint NPZ namespaces for reward units and advantage-std objectives."""
    prefix = "reward_normalized" if kind == "normalized" else kind
    packed = {f"{prefix}_model_gradient": gradient, f"{prefix}_head_variance": variance}
    if jacobian is not None:
        packed[f"{prefix}_head_jacobian"] = jacobian
    return packed


def unit_conversion_contracts():
    scales = np.array([2., 7., .25])
    raw_q = np.array([8., 14., -.5])
    norm_q = raw_q/scales
    for units, q in (("raw", raw_q), ("normalized", norm_q)):
        args = {"critic_reward_units": units}
        np.testing.assert_array_equal(q*critic_conversion_factor(args, "raw", scales), raw_q)
        np.testing.assert_array_equal(q*critic_conversion_factor(args, "normalized", scales), norm_q)
        feature = np.arange(6.).reshape(3, 2)
        factor = critic_conversion_factor(args, "normalized", scales)
        variance = np.einsum('sp,pq,sq->s', feature, np.eye(2), feature)
        np.testing.assert_allclose(np.einsum('sp,pq,sq->s', feature*factor[:, None], np.eye(2), feature*factor[:, None]), variance*factor**2)
    raw = np.arange(18., dtype=float).reshape(2, 1, 3, 3)
    norm = raw/scales[None, None, :, None]
    tail = .03*np.flip(raw, -1)
    bank = {"physics_raw_returns": raw, "physics_normalized_returns": norm,
            "physics_critic_bootstrapped_returns": norm+tail}
    fixed = matched_physics_returns(bank, {"critic_reward_units": "raw"}, metadata={"tail_units_protocol": "normalized_return_plus_discounted_critic_value"})
    np.testing.assert_allclose(fixed["physics_raw_critic_bootstrapped_returns"], raw+tail)
    np.testing.assert_array_equal(matched_physics_returns(bank, {})["physics_critic_bootstrapped_returns"], norm+tail)
    try:
        matched_physics_returns(bank, {"critic_reward_units": "raw"})
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown engine accepted for raw-tail recovery")
    bank["physics_raw_critic_bootstrapped_returns"] = raw+tail
    np.testing.assert_allclose(matched_physics_returns(bank, {"critic_reward_units": "raw"})["physics_raw_critic_bootstrapped_returns"], raw+tail)
    # Exercise the same initial pack and all comparison-loop updates as main.
    advantage_gradient = np.array([.25, -.5]); advantage_variance = np.array([.03, .07])
    advantage_jacobian = np.array([[1., 2.], [3., 4.]])
    packed = pressure_array_pack("advantage_normalized", advantage_gradient, advantage_variance, advantage_jacobian)
    for index, kind in enumerate(("raw", "normalized", "critic_bootstrapped"), 1):
        packed.update(pressure_array_pack(kind, np.full(2, index), np.full(2, index*10)))
    np.testing.assert_array_equal(packed["advantage_normalized_model_gradient"], advantage_gradient)
    np.testing.assert_array_equal(packed["advantage_normalized_head_variance"], advantage_variance)
    np.testing.assert_array_equal(packed["advantage_normalized_head_jacobian"], advantage_jacobian)
    np.testing.assert_array_equal(packed["reward_normalized_model_gradient"], np.full(2, 2))
    np.testing.assert_array_equal(packed["reward_normalized_head_variance"], np.full(2, 20))
    assert not any(key.startswith("normalized_") for key in packed)
    return ["independent per-owner raw/normalized Q and SE conversion", "raw-tail reconstruction and unchanged old normalized output", "unknown raw-tail rejection and explicit raw-tail idempotence", "full objective-array packing preserves advantage-normalized and reward-normalized namespaces through every comparison loop"]


def beta_scores(native, alpha, beta):
    """Scores for eta=logit(mean) and rho=log(concentration), holding other fixed."""
    total = alpha+beta
    lu = native.log()-torch.digamma(alpha[:, None])+torch.digamma(total[:, None])
    lv = torch.log1p(-native)-torch.digamma(beta[:, None])+torch.digamma(total[:, None])
    eta = (alpha*beta/total)[:, None]*(lu-lv)
    rho = alpha[:, None]*lu+beta[:, None]*lv
    return torch.cat((eta, rho), -1)


def action_covariance(scores, values):
    """Unbiased action covariance; values [...,S,A], scores [S,A,K]."""
    centered_scores = scores-scores.mean(-2, keepdims=True)
    centered_values = values-values.mean(-1, keepdims=True)
    return np.einsum('sak,...sa->...sk', centered_scores, centered_values)/(scores.shape[1]-1)


def crossed_covariance(scores, values):
    """Leading-order jackknife action uncertainty separated from CRN stream noise.

    values [R,H,S,A]. Action draws and continuation streams are independent axes.
    Raw cross-stream action covariance can be indefinite with few streams; retain
    that result instead of silently turning a negative estimate into certainty.
    """
    r, _, _, n = values.shape
    if r < 2 or n < 3:
        raise ValueError('Crossed decomposition requires R>=2 and A>=3')
    g = action_covariance(scores, values)
    sx = scores.sum(1)
    sy = values.sum(-1)
    sxy = np.einsum('sak,rhsa->rhsk', scores, values)
    minus = (sxy[..., None, :]-values[..., None]*scores[None, None]
             -(sx[None, None, :, None]-scores[None, None])
             *(sy[..., None, None]-values[..., None])/(n-1))/(n-2)
    pseudo = n*g[..., None, :]-(n-1)*minus
    z = pseudo-pseudo.mean(-2, keepdims=True)
    zsum = z.sum(0)
    same = np.einsum('rhsak,rhsal->hskl', z, z)
    all_pairs = np.einsum('hsak,hsal->hskl', zsum, zsum)
    action_pure = (all_pairs-same)/(r*(r-1)*n*(n-1))
    zbar = z.mean(0)
    action_observed = np.einsum('hsak,hsal->hskl', zbar, zbar)/(n*(n-1))
    delta = g-g.mean(0)
    continuation = np.einsum('rhsk,rhsl->hskl', delta, delta)/(r*(r-1))
    return {"replicate_gradients": g, "gradient": g.mean(0),
            "action_pure_covariance_raw": action_pure,
            "action_observed_covariance": action_observed,
            "continuation_covariance": continuation,
            "total_mc_covariance_raw": action_pure+continuation,
            "conservative_mc_sensitivity_covariance": action_observed+continuation}


def project_covariance(cov, directions):
    return np.einsum('sk,...skl,sl->...s', directions, cov, directions)


def covariance_info(cov):
    eig = np.linalg.eigvalsh(cov)
    return {"raw_minimum_eigenvalue": eig.min(), "raw_negative_eigenvalues": int((eig < 0).sum()),
            "raw_diagonal": summary(np.diagonal(cov, axis1=-2, axis2=-1))}


def cluster_interval(values, episodes, rng, replicates=2000):
    values = np.asarray(values)
    groups = [values[episodes == e].mean(0) for e in np.unique(episodes)]
    g = np.asarray(groups)
    samples = g[rng.integers(0, len(g), (replicates, len(g)))].mean(1)
    return {"source_episode_clusters": len(g), "episode_balanced_mean": g.mean(0),
            "bootstrap_95": np.quantile(samples, [.025, .975], axis=0)}


def compare(prediction, reference, head_variance, paired, episodes, rng, r):
    error = prediction-reference
    raw = np.diagonal(paired['total_mc_covariance_raw'], axis1=-2, axis2=-1)
    conservative = np.diagonal(paired['conservative_mc_sensitivity_covariance'], axis1=-2, axis2=-1)
    total = raw+head_variance
    continuation = np.diagonal(paired['continuation_covariance'], axis1=-2, axis2=-1)
    # Welch sensitivity treats conditional head variance as high-df and R-stream
    # continuation variance as df R-1. Negative action terms are not certified.
    positive = (raw >= 0) & (total > 0)
    df = total**2/np.maximum(continuation**2/(r-1), 1e-300)
    t = stats.t.ppf(.975, np.maximum(df, 1))
    sign = np.sign(prediction) == np.sign(reference)
    norm = np.linalg.norm(prediction, axis=-1)*np.linalg.norm(reference, axis=-1)
    cosine = (prediction*reference).sum(-1)/np.maximum(norm, 1e-300)
    coverage = np.where(positive, np.abs(error) <= t*np.sqrt(np.maximum(total, 0)), np.nan)
    conservative_coverage = np.abs(error) <= stats.t.ppf(.975, r-1)*np.sqrt(np.maximum(conservative+head_variance, 0))
    finite_rows = np.isfinite(coverage).all(-1)
    head_sd = np.sqrt(np.maximum(head_variance, 0))
    resolved_head = head_variance > 0
    sign_probability = np.where(resolved_head, stats.norm.cdf(np.abs(prediction)/np.maximum(head_sd, 1e-300)), np.nan)
    return {"conditional_head_same_sign_probability": summary(sign_probability),
            "error": summary(error), "reference_gradient": summary(reference),
            "prediction_gradient": summary(prediction), "sign_agreement": cluster_interval(sign.mean(-1), episodes, rng),
            "direction_cosine": cluster_interval(cosine, episodes, rng),
            "valid_raw_variance_entries": int(positive.sum()), "total_entries": int(positive.size),
            "conditional_head_plus_crossed_mc_t_sensitivity_coverage": summary(coverage),
            "coverage_episode_ci_complete_rows_only": (cluster_interval(coverage[finite_rows].mean(-1), episodes[finite_rows], rng)
                                                        if finite_rows.any() else None),
            "conservative_df_Rminus1_coverage_episode_ci": cluster_interval(conservative_coverage.mean(-1), episodes, rng),
            "mc_covariance": {k: covariance_info(paired[k]) for k in
                              ('action_pure_covariance_raw', 'continuation_covariance', 'total_mc_covariance_raw')},
            "note": "Sensitivity intervals, not certified coverage. Jackknife action component can be unresolved/negative; R continuation streams give R-1 variance degrees of freedom."}


def normalized_pressure(features, score_features, weights, eps=1e-8):
    """Bank-balanced expected-action std; not historical PPO minibatch preprocessing."""
    centered = features-features.mean(1, keepdims=True)
    advantage = centered@weights
    divisor = features.shape[0]*(features.shape[1]-1)
    std = np.sqrt(np.sum(advantage**2)/divisor)
    dw = np.einsum('sap,sa->p', centered, advantage)/divisor
    numerator = score_features@weights
    jac = score_features/(std+eps)-numerator[..., None]*dw/(max(std, 1e-300)*(std+eps)**2)
    return numerator/(std+eps), jac, {"bank_expected_action_advantage_std": std,
        "global_scale_derivative_max_absolute": np.abs(jac@weights).max(),
        "expected_eps_only_scale_derivative_max_absolute": np.abs(numerator*eps/(std+eps)**2).max(),
        "scale_identity_max_error": np.abs(jac@weights-numerator*eps/(std+eps)**2).max(),
        "scope": "Fresh action-bank within-state centering and global action variance; full normalizer derivative included. Not historical MC8 baseline/minibatch512 PPO uncertainty."}


def normalizer_diagnostics(cp, module, agent, api, earlier=None):
    _, _, scale = api.normalizer_arrays(cp)
    result = {"reward_scale": summary(scale), "reward_scale_cv": np.std(scale)/np.mean(scale),
              "per_owner_reward_scale": scale,
              "scope": "Per-owner associations are descriptive. History was LAP-resampled; sampling frequency is not reweighted again."}
    history = cp.get('training_history')
    if history and cp.get('counters', {}).get('critic_updates', 0) > 0:
        obs = np.asarray(history['observations']).reshape(-1, agent.actor[0].in_features)
        actions = np.asarray(history['actions']).reshape(len(obs), -1)
        targets = np.asarray(history['targets']).reshape(-1)
        owner = np.asarray(history['clusters']).reshape(-1).astype(np.int64) % len(scale)
        forward = graph_compile(agent.q_values)
        prediction = np.concatenate([forward(torch.as_tensor(obs[i:i+4096], device='cuda'),
                                            torch.as_tensor(actions[i:i+4096], device='cuda')).mean(-1).detach().cpu().numpy()
                                     for i in range(0, len(obs), 4096)])
        residual = prediction-targets
        probabilities = np.asarray(history['probabilities']).reshape(-1)
        saved_args = cp['args'] if isinstance(cp['args'], dict) else vars(cp['args'])
        priority = np.maximum(np.abs(residual), float(saved_args['min_priority']))**float(saved_args['lap_alpha'])
        result['owner'] = [{"id": k, "rows": int((owner == k).sum()),
                            "sampled_row_fraction": float((owner == k).mean()),
                            "absolute_target_mass_fraction": np.abs(targets[owner == k]).sum()/max(np.abs(targets).sum(), 1e-300),
                            "target": summary(targets[owner == k]), "absolute_residual": summary(abs(residual[owner == k])),
                            "recorded_sampling_probability": summary(probabilities[owner == k]),
                            "recomputed_priority_mass_fraction": priority[owner == k].sum()/priority.sum()}
                           for k in range(len(scale))]
        row_scale = scale[owner]
        def corr(a, b):
            return np.corrcoef(a, b)[0, 1] if np.std(a) and np.std(b) else None
        result['row_reward_scale_correlation'] = {"absolute_residual": corr(row_scale, abs(residual)),
                                                "target": corr(row_scale, targets),
                                                "recorded_sampling_probability": corr(row_scale, probabilities)}
        result['priority_note'] = 'Recomputed priorities use final mean-Q residual with trainer floor/exponent, a diagnostic proxy; not actual historical twin-max priorities or full-buffer priority shares.'
    if earlier is not None:
        _, _, before = api.normalizer_arrays(earlier)
        if len(before) == len(scale):
            ratio = scale/before
            result['temporal_drift'] = {"earlier_step": earlier['counters']['global_step'],
                                      "current_step": cp['counters']['global_step'], "scale_ratio": ratio,
                                      "ratio_summary": summary(ratio),
                                      "note": "Same owner index across time does not imply same sampled state or trajectory."}
    return result


def load_api(path):
    spec = importlib.util.spec_from_file_location('sale_beta_audit_reference', path)
    if spec is None or spec.loader is None:
        raise ImportError(f'Cannot construct module loader for frozen audit source: {path}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module


def contracts(output, reference_source, model_module):
    unit_checks = unit_conversion_contracts()
    torch.manual_seed(1)
    alpha = torch.tensor([[2., 3.]], device='cuda', dtype=torch.float64)
    beta = torch.tensor([[4., 5.]], device='cuda', dtype=torch.float64)
    native = torch.distributions.Beta(alpha, beta).sample((131072,)).transpose(0, 1)
    score = beta_scores(native, alpha, beta)
    x, s = native.detach().cpu().numpy(), score.detach().cpu().numpy()
    mean = alpha/(alpha+beta)
    truth = torch.cat((mean*(1-mean), torch.zeros_like(mean)), -1).cpu().numpy()
    g = action_covariance(s, x.sum(-1))
    contributions = s*(x.sum(-1)-x.sum(-1).mean(1))[:, :, None]
    se = contributions.std(1)/np.sqrt(x.shape[1])
    assert np.max(abs(g-truth)/se) < 6
    assert np.max(abs(action_covariance(s, x.sum(-1)+1000)-g)) < 1e-10
    rng = np.random.default_rng(1)
    scores = rng.normal(size=(3, 64, 4))
    fixed = rng.normal(size=(1, 2, 3, 64))
    values = np.repeat(fixed, 4, 0)
    d = crossed_covariance(scores, values)
    assert np.max(abs(d['continuation_covariance'])) < 1e-25
    assert np.max(abs(d['action_pure_covariance_raw']-d['action_observed_covariance'])) < 1e-14
    interaction = crossed_covariance(scores, values*np.array([1., -1., 1., -1.])[:, None, None, None])
    assert np.max(abs(interaction['action_pure_covariance_raw']+d['action_observed_covariance']/3)) < 1e-14
    assert np.max(abs(interaction['action_observed_covariance'])) < 1e-25
    features = rng.normal(size=(3, 64, 7)); w = rng.normal(size=7)
    sf = np.einsum('sak,sap->skp', scores-scores.mean(1, keepdims=True), features)/(64-1)
    val, jac, detail = normalized_pressure(features, sf, w)
    direction = rng.normal(size=7); h = 1e-5
    fd = (normalized_pressure(features, sf, w+h*direction)[0]-normalized_pressure(features, sf, w-h*direction)[0])/(2*h)
    assert np.max(abs(fd-jac@direction)) < 1e-8
    assert detail['scale_identity_max_error'] < 1e-12
    # Exercise the real consumer boundary: Dynamo must resolve the dynamically
    # loaded frozen helper's module, and its twin-head basis must reconstruct Q.
    from types import SimpleNamespace
    import gymnasium as gym
    api = load_api(reference_source)
    implementation = importlib.import_module(model_module)
    args = implementation.Args()
    spaces = SimpleNamespace(
        single_observation_space=gym.spaces.Box(-np.inf, np.inf, (17,), np.float32),
        single_action_space=gym.spaces.Box(-1., 1., (6,), np.float32))
    agent = implementation.Agent(spaces, args).cuda().requires_grad_(False)
    observation = torch.randn(32, 17, device='cuda')
    physical_action = torch.randn(32, 6, device='cuda').tanh()
    compiled_features = graph_compile(lambda o, a: api.joint_features(agent, o, a))
    feature = compiled_features(observation, physical_action)
    q = graph_compile(agent.q_values)(observation, physical_action).mean(-1)
    weight = api.head_parameters(agent).flatten()
    torch.testing.assert_close(feature@weight/2, q, atol=2e-5, rtol=2e-5)
    report = {"passed": 8+len(unit_checks), "beta_mean_score_max_mc_z": np.max(abs(g-truth)/se),
              "checks": ['Beta analytic mean score identity', 'baseline invariance', 'zero continuation covariance for identical streams',
                         'cross-stream jackknife variance identity', 'interaction-only cross-stream subtraction with raw negative retention', 'normalized pressure directional finite difference', 'normalization scale invariance', 'frozen dynamic-module compiled joint-feature/Q integration']+unit_checks,
              'compiled_reference_sha256': digest(reference_source),
              'compiled_model_module': model_module, 'compiled_model_module_sha256': digest(implementation.__file__)}
    output.mkdir(parents=True, exist_ok=True)
    (output/'sale_beta_contracts.json').write_text(json.dumps(encode(report), indent=2))
    print(json.dumps(encode(report)), flush=True)


def plots(directory, arrays, dimensions):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ref = arrays['normalized_physics_gradient'][-1]
    pred = arrays['reward_normalized_model_gradient']
    head = np.sqrt(np.maximum(arrays['reward_normalized_head_variance'], 0))
    continuation = arrays['normalized_paired_error_continuation_covariance'][-1]
    pure = arrays['normalized_paired_error_action_pure_covariance_raw'][-1]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    for ax, part, label in ((axes[0, 0], slice(None, dimensions), 'Beta mean pressure'),
                            (axes[0, 1], slice(dimensions, None), 'Beta concentration pressure')):
        ax.errorbar(ref[:, part].ravel(), pred[:, part].ravel(), yerr=1.96*head[:, part].ravel(),
                    fmt='.', alpha=.55, capsize=1)
        lo = min(ref[:, part].min(), pred[:, part].min()); hi = max(ref[:, part].max(), pred[:, part].max())
        ax.plot([lo, hi], [lo, hi], 'k--', lw=1)
        ax.set(xlabel='Independent finite-horizon physics score integral', ylabel='Q score integral, conditional head 1.96 SE', title=label)
    cv = np.diagonal(continuation, axis1=-2, axis2=-1).ravel()
    av = np.diagonal(pure, axis1=-2, axis2=-1).ravel()
    axes[1, 0].scatter(cv, av, s=10)
    axes[1, 0].axhline(0, c='k', lw=1)
    axes[1, 0].set(xlabel='Continuation variance of paired Q-return score error', ylabel='Raw cross-stream action variance estimate', title='Crossed MC components; negatives retained')
    movement = arrays['actual_actor_coordinate_movement']
    axes[1, 1].scatter(np.sum(ref*movement, -1), np.sum(pred*movement, -1))
    axes[1, 1].axhline(0, c='k', lw=1); axes[1, 1].axvline(0, c='k', lw=1)
    axes[1, 1].set(xlabel='Physics first-order actor-movement projection', ylabel='Q first-order actor-movement projection', title='One dot per source state')
    fig.suptitle('Beta score identity: finite-bank estimates, conditional uncertainty')
    fig.tight_layout(); fig.savefig(directory/'sale_beta_pressure.png', dpi=170); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--module', default='cleanrl.ppo_continuous_action_q_sale_v7')
    p.add_argument('--bank', type=Path)
    p.add_argument('--mechanism-dir', type=Path)
    p.add_argument('--mechanism-source', type=Path, default=ROOT/'scripts/audit_q_sale_mechanism.py')
    p.add_argument('--earlier-checkpoint', type=Path)
    p.add_argument('--output-dir', type=Path, default=ROOT/'benchmarks/q_sale_v7/sale_beta_bank')
    p.add_argument('--seed', type=int, default=1)
    p.add_argument('--contracts-only', action='store_true')
    cli = p.parse_args()
    configure_runtime(cudnn_deterministic=True, matmul_precision="highest", allow_tf32=False)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    if cli.contracts_only:
        contracts(cli.output_dir, cli.mechanism_source, cli.module)
        return
    if any(x is None for x in (cli.checkpoint, cli.bank, cli.mechanism_dir)):
        p.error('--checkpoint, --bank and --mechanism-dir are required')
    api = load_api(cli.mechanism_source)
    cp = torch.load(cli.checkpoint, map_location='cpu', weights_only=False)
    module, args, agent = api.load_agent(cp, cli.module)
    prefit = cp.get('prefit')
    if not prefit or not cp.get('prefit_matches_audit'):
        raise ValueError('Matched saved behavior actor is unavailable')
    metadata = json.loads(cli.bank.with_name(cli.bank.name.replace('_mechanism_arrays.npz', '_mechanism.json')).read_text())
    cm = json.loads((cli.mechanism_dir/'sale_mechanisms.json').read_text())
    for record in (metadata, cm):
        if record.get('checkpoint_sha256') != digest(cli.checkpoint) or record.get('module_sha256') != digest(module.__file__):
            raise ValueError('Checkpoint/module identity mismatch in bank or head covariance')
    if cm.get('audit_sha256') != digest(cli.mechanism_source):
        raise ValueError('Select the exact frozen --mechanism-source used for the conditional covariance')
    if metadata.get('protocol', {}).get('policy_source') != 'behavior':
        raise ValueError('Physics continuation must use the matched behavior actor')
    sampling = metadata.get('action_bank_sampling', {})
    if sampling.get('method') != 'Independent CUDA Beta draws, isolated CUDA RNG fork' or sampling.get('native_clipping_fraction') != 0:
        raise ValueError('Unclipped IID Beta sampling provenance is required for the continuous score identity')
    bank = np.load(cli.bank)
    covfile = np.load(cli.mechanism_dir/'sale_mechanisms.npz')
    obs = torch.as_tensor(bank['source_observations'], device='cuda', dtype=torch.float32)
    native = torch.as_tensor(bank['action_bank_native_actions'], device='cuda', dtype=torch.float32)
    if not ((native > 0) & (native < 1)).all():
        raise ValueError('Endpoint clipping invalidates the continuous Beta score identity; use interior IID action draws')
    behavior = copy.deepcopy(agent)
    behavior.actor.load_state_dict(prefit['actor'])
    alpha, beta = graph_compile(behavior.policy)(obs)
    behavior_identity_error = {}
    for name, actual in (('alpha', alpha), ('beta', beta)):
        expected = bank[f'action_bank_{name}']
        actual_cpu = api.cpu(actual)
        difference = np.abs(actual_cpu-expected)
        behavior_identity_error[name] = {'max_absolute': float(difference.max()),
                                         'max_relative': float((difference/np.maximum(np.abs(expected), 1e-300)).max())}
        if not np.allclose(actual_cpu, expected, rtol=2e-5, atol=2e-6):
            raise ValueError(f'Action bank {name} does not match saved behavior actor; errors={behavior_identity_error[name]}, rtol=2e-5, atol=2e-6; precision={torch.get_float32_matmul_precision()}, allow_tf32={torch.backends.cuda.matmul.allow_tf32}')
    score = api.cpu(beta_scores(native.double(), alpha.double(), beta.double()))
    states, actions, dimensions = native.shape
    repeated = obs[:, None].expand(-1, actions, -1).reshape(states*actions, -1)
    physical = (2*native-1).reshape(states*actions, dimensions)
    feature_fn = graph_compile(lambda o, a: api.joint_features(agent, o, a))
    phi = api.cpu(feature_fn(repeated, physical)).astype(np.float64).reshape(states, actions, -1)/2
    w = api.cpu(api.head_parameters(agent)).astype(np.float64).reshape(-1)
    q = phi@w
    sf = np.einsum('sak,sap->skp', score-score.mean(1, keepdims=True), phi)/(actions-1)
    gq = sf@w
    covariance = covfile['head_covariance']
    head_var = np.einsum('skp,pq,skq->sk', sf, covariance, sf)
    norm_g, norm_jac, norm_report = normalized_pressure(phi, sf, w)
    norm_var = np.einsum('skp,pq,skq->sk', norm_jac, covariance, norm_jac)
    post_alpha, post_beta = graph_compile(agent.policy)(obs)
    before = torch.cat((torch.log(alpha/beta), torch.log(alpha+beta)), -1)
    after = torch.cat((torch.log(post_alpha/post_beta), torch.log(post_alpha+post_beta)), -1)
    movement = api.cpu(after-before).astype(float)
    behavior_kappa = api.cpu(alpha+beta).astype(float)
    post_kappa = api.cpu(post_alpha+post_beta).astype(float)
    before_mean = api.cpu(alpha/(alpha+beta)).astype(float)
    after_mean = api.cpu(post_alpha/(post_alpha+post_beta)).astype(float)
    variance_ratio = (after_mean*(1-after_mean)/(post_kappa+1))/(before_mean*(1-before_mean)/(behavior_kappa+1))
    concentration_only_variance_ratio = (behavior_kappa+1)/(post_kappa+1)
    episodes = bank['source_episode_ids']
    rng = np.random.default_rng(cli.seed)
    arrays = {'scores': score, 'head_features': phi, 'score_head_features': sf, 'q_values': q,
              'model_gradient': gq, 'model_head_variance': head_var,
              'actual_actor_coordinate_movement': movement, 'actual_actor_variance_ratio': variance_ratio,
              'actual_actor_concentration_only_variance_ratio': concentration_only_variance_ratio,
              'behavior_alpha': api.cpu(alpha), 'behavior_beta': api.cpu(beta),
              'post_actor_alpha': api.cpu(post_alpha), 'post_actor_beta': api.cpu(post_beta),
              'source_episode_ids': episodes,
              'horizons': bank['horizons']}
    arrays.update(pressure_array_pack('advantage_normalized', norm_g, norm_var, norm_jac))
    earlier = torch.load(cli.earlier_checkpoint, map_location='cpu', weights_only=False) if cli.earlier_checkpoint else None
    report = {'checkpoint_sha256': digest(cli.checkpoint), 'module_sha256': digest(module.__file__),
              'audit_sha256': digest(__file__), 'mechanism_source_sha256': digest(cli.mechanism_source),
              'physics_bank_sha256': digest(cli.bank), 'physics_metadata_sha256': digest(cli.bank.with_name(cli.bank.name.replace('_mechanism_arrays.npz', '_mechanism.json'))),
              'runtime_precision': {'float32_matmul_precision': torch.get_float32_matmul_precision(),
                                    'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                                    'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
                                    'cudnn_deterministic': torch.backends.cudnn.deterministic,
                                    'note': 'Matches precise physics-bank and conditional-head audit highest/TF32-disabled policy.'},
              'behavior_actor_bank_identity_errors': behavior_identity_error,
              'behavior_actor_bank_identity_tolerance': {'rtol': 2e-5, 'atol': 2e-6},
              'actor_update': cp.get('actor_update', args.actor_mode),
              'actor_score_integral_scope': 'Score-function integration estimates derivatives of frozen expected Q for the saved behavior Beta policy, including for a pathwise actor. This does not reconstruct the optimizer estimator or any PPO update.',
              'critic_reward_units': critic_reward_units(args), 'checkpoint_reward_units_metadata': cp.get('reward_units'),
              'states': states, 'first_actions_per_state': actions, 'source_episode_clusters': len(np.unique(episodes)),
              'score_mean': summary(score.mean(1)), 'action_bank_sampling': metadata.get('action_bank_sampling'),
              'normalization_diagnostic': {**norm_report,
                  'actual_movement_projected_normalized_pressure': float(np.mean(np.sum(norm_g*movement, axis=-1))),
                  'actual_movement_projected_normalized_head_variance': float(np.einsum('sk,skp->p', movement, norm_jac)@covariance@np.einsum('sk,skp->p', movement, norm_jac)/states**2)},
              'reward_normalization': normalizer_diagnostics(cp, module, agent, api, earlier),
              'array_objectives': {'advantage_normalized_*': 'Score objective divided by estimated bank-global within-state advantage std; Jacobian differentiates std.',
                                   'reward_normalized_*': 'Unnormalized score objective in frozen per-owner normalized reward units; variance uses identical per-owner unit conversion.',
                                   'model_gradient/model_head_variance': 'Unnormalized score objective in checkpoint critic reward units.'},
              'coordinate_order': ['logit(mean) for all action dimensions', 'log(concentration) for all action dimensions'],
              'concentration_sign_semantics': 'Positive dJ/dlog(kappa) rewards increasing concentration and contracts variance at fixed mean; negative rewards expansion. These are local score pressures, not guaranteed whole-network update signs.',
              'actual_actor_distribution_change': {
                  'log_concentration_change': summary(movement[:, dimensions:]),
                  'concentration_increased_fraction': cluster_interval((movement[:, dimensions:] > 0).mean(-1), episodes, rng),
                  'concentration_only_variance_ratio': summary(concentration_only_variance_ratio),
                  'actual_variance_ratio_including_mean_change': summary(variance_ratio),
                  'actual_variance_contracted_fraction': cluster_interval((variance_ratio < 1).mean(-1), episodes, rng)},
              'source_occupancy_scope': metadata.get('source_occupancy_scope'),
              'comparisons': {}, 'limitations': [
                  'Beta score-function identity is exact; integration uses a finite IID first-action bank, not exact numerical quadrature.',
                  'Physics raw/normalized finite-horizon returns are independent of fitted Q but omit a discounted tail. Critic-bootstrapped tails share Q and are sensitivity checks.',
                  'Conditional frozen-head covariance excludes feature/SALE, target, optimizer, and policy-lag uncertainty; twins include their joint cross-covariance. Head sign probabilities use a local Gaussian sensitivity approximation, not a validated posterior.',
                  'Crossed action/continuation decomposition is a leading-order jackknife estimate. R=4 stream variances have only 3 degrees of freedom; negative action components are retained.',
                  'Same first-action bank is used for critic and physics; paired error decomposition accounts for that covariance.',
                  'Whole-burst actor-output coordinate movement is a first-order projection at saved source states, not historical PPO gradient replay or a predicted return improvement.',
                  'Source episodes determine independent state clusters; action draws and continuation streams do not increase the number of source episodes.',
                  'Normalized expected-bank pressure differentiates its own global variance; it is not historical MC8-baseline/minibatch512 PPO uncertainty. Raw gradient calibration is primary.'
              ]}
    # Keep prefit point evidence separate: it was the actor's actual frozen Q,
    # but was fit under an earlier policy, so matched-policy calibration is not asserted.
    old = copy.deepcopy(agent)
    old.critic.load_state_dict(prefit['critic']); old.fixed_encoder.load_state_dict(prefit['fixed_encoder'])
    oldphi = api.cpu(graph_compile(lambda o, a: api.joint_features(old, o, a))(repeated, physical)).astype(float).reshape(states, actions, -1)/2
    oldw = api.cpu(api.head_parameters(old)).astype(float).reshape(-1)
    oldq = oldphi@oldw
    oldsf = np.einsum('sak,sap->skp', score-score.mean(1, keepdims=True), oldphi)/(actions-1)
    oldg = oldsf@oldw
    arrays.update(prefit_q_values=oldq, prefit_gradient=oldg)
    report['prefit_scope'] = ('Before-fit critic diagnostic, not the postfit-Q source used by this actor; older-policy fitting means errors combine fit error with policy lag.' if cp.get('actor_Q_source') == 'postfit' else 'Actual actor frozen-Q source; older-policy fitting means model-to-current-behavior-return errors combine fit error with policy lag.')
    matched_tail = matched_physics_returns(bank, args, prefix='action_bank_', metadata=metadata)
    for kind in ('raw', 'normalized', 'critic_bootstrapped'):
        key = f'action_bank_physics_{kind}_returns'
        values = (matched_tail['physics_raw_critic_bootstrapped_returns'] if kind == 'critic_bootstrapped' and critic_reward_units(args) == 'raw' else bank[key]).astype(float)
        r = len(values)
        factor = critic_conversion_factor(args, kind, bank['source_reward_scales'].reshape(states))
        unit_q, unit_oldq = q*factor[:, None], oldq*factor[:, None]
        unit_gq, unit_oldg = gq*factor[:, None], oldg*factor[:, None]
        unit_sf, unit_var = sf*factor[:, None, None], head_var*factor[:, None]**2
        physics = crossed_covariance(score, values)
        paired = crossed_covariance(score, unit_q[None, None]-values)
        oldpaired = crossed_covariance(score, unit_oldq[None, None]-values)
        arrays.update(pressure_array_pack(kind, unit_gq, unit_var))
        for prefix, data in (('physics', physics), ('paired_error', paired), ('prefit_paired_error', oldpaired)):
            for k, v in data.items():
                arrays[f'{kind}_{prefix}_{k}'] = v
        source = {}
        for h, horizon in enumerate(bank['horizons']):
            part = {k: v[:, h] if k == 'replicate_gradients' else v[h] for k, v in paired.items()}
            source[str(horizon)] = compare(unit_gq, physics['gradient'][h], unit_var, part, episodes, rng, r)
            source[str(horizon)]['mean_pressure'] = compare(unit_gq[:, :dimensions], physics['gradient'][h, :, :dimensions], unit_var[:, :dimensions],
                {k: (v[..., :dimensions] if k in ('gradient', 'replicate_gradients') else v[..., :dimensions, :dimensions]) for k, v in part.items()}, episodes, rng, r)
            source[str(horizon)]['concentration_pressure'] = compare(unit_gq[:, dimensions:], physics['gradient'][h, :, dimensions:], unit_var[:, dimensions:],
                {k: (v[..., dimensions:] if k in ('gradient', 'replicate_gradients') else v[..., dimensions:, dimensions:]) for k, v in part.items()}, episodes, rng, r)
            kappa_q = unit_gq[:, dimensions:]
            kappa_reference = physics['gradient'][h, :, dimensions:]
            kappa_head_sd = np.sqrt(np.maximum(unit_var[:, dimensions:], 0))
            physics_conservative_sd = np.sqrt(np.maximum(np.diagonal(physics['conservative_mc_sensitivity_covariance'][h], axis1=-2, axis2=-1)[:, dimensions:], 0))
            tq = stats.t.ppf(.975, r-1)
            source[str(horizon)]['concentration_variance_pressure'] = {
                'model_contraction_positive_fraction': cluster_interval((kappa_q > 0).mean(-1), episodes, rng),
                'model_expansion_negative_fraction': cluster_interval((kappa_q < 0).mean(-1), episodes, rng),
                'model_conditional_head_95_contraction_positive_fraction': cluster_interval((kappa_q-1.96*kappa_head_sd > 0).mean(-1), episodes, rng),
                'model_conditional_head_95_expansion_negative_fraction': cluster_interval((kappa_q+1.96*kappa_head_sd < 0).mean(-1), episodes, rng),
                'physics_point_contraction_positive_fraction': cluster_interval((kappa_reference > 0).mean(-1), episodes, rng),
                'physics_point_expansion_negative_fraction': cluster_interval((kappa_reference < 0).mean(-1), episodes, rng),
                'physics_conservative_Rminus1_t_contraction_positive_fraction': cluster_interval((kappa_reference-tq*physics_conservative_sd > 0).mean(-1), episodes, rng),
                'physics_conservative_Rminus1_t_expansion_negative_fraction': cluster_interval((kappa_reference+tq*physics_conservative_sd < 0).mean(-1), episodes, rng),
                'scope': 'Fixed-mean log-concentration pressure; positive contracts variance, negative expands. Model intervals exclude feature/TD/optimization bias; physics t intervals are finite-bank MC sensitivity.'}
            projection = (physics['gradient'][h]*movement).sum(-1)
            q_projection = (unit_gq*movement).sum(-1)
            head_projection = np.einsum('sk,skp->sp', movement, unit_sf)
            global_feature = head_projection.mean(0)
            source[str(horizon)]['actual_actor_movement_projection'] = {
                'physics': cluster_interval(projection, episodes, rng),
                'post_q': cluster_interval(q_projection, episodes, rng),
                'prefit_actor_q': cluster_interval((unit_oldg*movement).sum(-1), episodes, rng),
                'post_q_global_state_mean_head_variance': global_feature@covariance@global_feature,
                'post_q_mean_per_state_head_variance': np.einsum('sp,pq,sq->s', head_projection, covariance, head_projection),
                'paired_raw_mc_variance_per_state': project_covariance(paired['total_mc_covariance_raw'][h], movement),
                'paired_continuation_variance_per_state': project_covariance(paired['continuation_covariance'][h], movement),
                'note': 'Conditional head sharing across states retained for global mean. MC variances are per-state; no unsupported independence across source-state CRN streams is assumed.'}
        clip_count = metadata.get('action_bank_physics_protocol', {}).get('normalized_reward_clip_count')
        report['comparisons'][kind] = {'horizons': source, 'critic_reward_units': critic_reward_units(args),
            'model_conversion_factors': factor, 'normalized_reward_clip_count': clip_count,
            'return_units': (critic_reward_units(args) if kind == 'critic_bootstrapped' else kind),
            'conversion_note': ('Identity conversion in critic units.' if np.all(factor == 1) else 'Frozen per-source reward-scale conversion. Exact reward-unit mapping for this bank only if recorded reward clip count is zero; this does not establish historical Bellman/normalizer stationarity.'),
            'tail_note': ('Raw critic tail uses explicit raw-tail field, or verified legacy-engine rawR+(bootR-normalizedR) recovery; no resimulation or repeated conversion.' if critic_reward_units(args) == 'raw' and kind == 'critic_bootstrapped' else 'Original bank returns retained.')}
    cli.output_dir.mkdir(parents=True, exist_ok=True)
    plots(cli.output_dir, arrays, dimensions)
    np.savez_compressed(cli.output_dir/'sale_beta_bank_arrays.npz', **arrays)
    (cli.output_dir/'sale_beta_bank.json').write_text(json.dumps(encode(report), indent=2, allow_nan=False))
    print(json.dumps(encode({'output_dir': str(cli.output_dir), 'states': states, 'source_episode_clusters': len(np.unique(episodes))})), flush=True)


if __name__ == '__main__':
    main()
